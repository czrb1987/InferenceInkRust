//! T204: mixes, norms, controllers, short convolutions and the message bank against the
//! reference traces (all three prompts, every recorded step, all 48 visits).

use std::path::PathBuf;
use std::sync::Arc;
use std::time::Duration;

use anyhow::{ensure, Context, Result};
use inkling::config::Config;
use inkling::golden::{rel_rms, visit_key, Golden};
use inkling::gpu::{Gpu, Weights};
use inkling::model::blocks::{
    BlockKernels, ControllerSite, ControllerSpec, Controllers, Mix, Norm, NormRow, NormSet,
    Precision, ShortConv, CONV_STATE_ROWS, HIDDEN, MAX_STATES, MESSAGE_QUERIES,
};
use inkling::weights::Checkpoint;

/// SPEC section 4, "Unit".
const GATE: f64 = 0.005;
const NAMES: [&str; 3] = ["fridge", "merge", "riddle"];
const VISITS: usize = 48;
/// First visit of the second pass and first visit after the third (messages exist between).
const MESSAGE_VISITS: std::ops::Range<usize> = 18..42;
const F32: usize = size_of::<f32>();

/// Worst error and best time per call of one block over all cases.
struct Stats {
    block: &'static str,
    worst: f64,
    micros: f64,
    cases: usize,
}

impl Stats {
    fn new(block: &'static str) -> Self {
        Self {
            block,
            worst: 0.0,
            micros: f64::INFINITY,
            cases: 0,
        }
    }

    fn record(&mut self, got: &[f32], want: &[f32]) {
        self.worst = self.worst.max(rel_rms(got, want));
        self.cases += 1;
    }

    fn time(&mut self, total: Duration, calls: usize) {
        self.micros = self.micros.min(total.as_secs_f64() * 1e6 / calls as f64);
    }

    fn report(&self) {
        let timing = if self.micros.is_finite() {
            format!("{:>7.2} us/call", self.micros)
        } else {
            "      - us/call".to_owned()
        };
        println!(
            "block {:<12} worst rel RMS {:.3e}  {timing}  ({} cases)",
            self.block, self.worst, self.cases
        );
    }
}

fn alloc_with(gpu: &Gpu, data: &[f32]) -> Result<inkling::gpu::Buffer> {
    let buffer = gpu.alloc::<f32>(data.len().max(1))?;
    buffer.write(data)?;
    Ok(buffer)
}

/// One recorded step of one prompt: the base golden and its trace.
struct Step<'g> {
    base: &'g Golden,
    trace: &'g Golden,
    step: usize,
}

impl Step<'_> {
    fn base(&self, visit: usize, name: &str) -> Result<Vec<f32>> {
        self.base.f32(&visit_key(self.step, visit, name))
    }

    fn trace(&self, visit: usize, name: &str) -> Result<Vec<f32>> {
        self.trace.f32(&visit_key(self.step, visit, name))
    }

    fn has(&self, visit: usize, name: &str) -> bool {
        self.trace.has(&visit_key(self.step, visit, name))
    }
}

// ---------------------------------------------------------------------------------------
// Mix
// ---------------------------------------------------------------------------------------

struct MixCase<'m> {
    mix: &'m Mix<'m>,
    blocks: Vec<f32>,
    partial: Vec<f32>,
    want: Vec<f32>,
}

/// Runs every case in one pass (twice: warm-up, then timed) and returns the outputs.
fn run_mixes(gpu: &Gpu, cases: &[MixCase]) -> Result<(Vec<Vec<f32>>, Duration)> {
    let row = MAX_STATES * HIDDEN;
    let mut blocks = vec![0.0f32; cases.len() * row];
    let mut partials = Vec::with_capacity(cases.len() * HIDDEN);
    for (i, case) in cases.iter().enumerate() {
        blocks[i * row..i * row + case.blocks.len()].copy_from_slice(&case.blocks);
        partials.extend_from_slice(&case.partial);
    }
    let blocks = alloc_with(gpu, &blocks)?;
    let partials = alloc_with(gpu, &partials)?;
    let out = gpu.alloc::<f32>(cases.len() * MESSAGE_QUERIES * HIDDEN)?;
    let mut time = Duration::ZERO;
    for _ in 0..2 {
        let mut pass = gpu.pass()?;
        for (i, case) in cases.iter().enumerate() {
            case.mix.encode(
                &mut pass,
                blocks.at(i * row * F32),
                case.blocks.len() / HIDDEN,
                partials.at(i * HIDDEN * F32),
                out.at(i * MESSAGE_QUERIES * HIDDEN * F32),
            )?;
        }
        time = pass.finish()?.gpu;
    }
    let all = out.read::<f32>();
    let outputs = cases
        .iter()
        .enumerate()
        .map(|(i, case)| {
            let start = i * MESSAGE_QUERIES * HIDDEN;
            all[start..start + case.want.len()].to_vec()
        })
        .collect();
    Ok((outputs, time))
}

fn score_mixes(gpu: &Gpu, cases: &[MixCase], stats: &mut Stats) -> Result<()> {
    let (outputs, time) = run_mixes(gpu, cases)?;
    for (case, got) in cases.iter().zip(&outputs) {
        stats.record(got, &case.want);
    }
    stats.time(time, cases.len());
    Ok(())
}

// ---------------------------------------------------------------------------------------
// Norm
// ---------------------------------------------------------------------------------------

struct NormCase<'n> {
    norm: &'n Norm<'n>,
    x: Vec<f32>,
    want: Vec<f32>,
}

fn run_norms(gpu: &Gpu, cases: &[NormCase]) -> Result<(Vec<Vec<f32>>, Duration)> {
    let x: Vec<f32> = cases.iter().flat_map(|c| c.x.iter().copied()).collect();
    let x = alloc_with(gpu, &x)?;
    let out = gpu.alloc::<f32>(cases.len() * HIDDEN)?;
    let mut time = Duration::ZERO;
    for _ in 0..2 {
        let mut pass = gpu.pass()?;
        for (i, case) in cases.iter().enumerate() {
            case.norm
                .encode(&mut pass, x.at(i * HIDDEN * F32), out.at(i * HIDDEN * F32))?;
        }
        time = pass.finish()?.gpu;
    }
    let all = out.read::<f32>();
    Ok((all.chunks(HIDDEN).map(<[f32]>::to_vec).collect(), time))
}

// ---------------------------------------------------------------------------------------
// Controller
// ---------------------------------------------------------------------------------------

struct ControllerCase<'c> {
    controller: &'c Controllers<'c>,
    x: Vec<f32>,
    message: Vec<f32>,
    want: Vec<f32>,
}

fn run_controllers(gpu: &Gpu, cases: &[ControllerCase]) -> Result<(Vec<Vec<f32>>, Duration)> {
    let x: Vec<f32> = cases.iter().flat_map(|c| c.x.iter().copied()).collect();
    let message: Vec<f32> = cases
        .iter()
        .flat_map(|c| c.message.iter().copied())
        .collect();
    let (x, message) = (alloc_with(gpu, &x)?, alloc_with(gpu, &message)?);
    let out = gpu.alloc::<f32>(cases.len() * HIDDEN)?;
    let mut time = Duration::ZERO;
    for _ in 0..2 {
        let mut pass = gpu.pass()?;
        for (i, case) in cases.iter().enumerate() {
            let at = i * HIDDEN * F32;
            case.controller
                .encode(&mut pass, x.at(at), message.at(at), out.at(at))?;
        }
        time = pass.finish()?.gpu;
    }
    let all = out.read::<f32>();
    Ok((all.chunks(HIDDEN).map(<[f32]>::to_vec).collect(), time))
}

// ---------------------------------------------------------------------------------------
// ShortConv
// ---------------------------------------------------------------------------------------

struct ConvCase<'c> {
    conv: &'c ShortConv<'c>,
    x: Vec<f32>,
    state: Vec<f32>,
    residual: Option<Vec<f32>>,
    output: Precision,
    want_out: Vec<f32>,
    /// Layer visit and call number of the site, to find the next step's state.
    visit: usize,
    site: usize,
}

/// Returns outputs and advanced states. States are re-uploaded for the timed run, so both
/// passes see the same input.
/// Outputs, advanced states and GPU time of one chain of convolutions.
struct ConvRun {
    outputs: Vec<Vec<f32>>,
    states: Vec<Vec<f32>>,
    time: Duration,
}

fn run_convs(gpu: &Gpu, cases: &[ConvCase]) -> Result<ConvRun> {
    let max = HIDDEN;
    let x_all = alloc_with(gpu, &stack(cases.iter().map(|c| &c.x), max))?;
    let residual_all = alloc_with(
        gpu,
        &stack(
            cases.iter().map(|c| c.residual.as_ref().unwrap_or(&c.x)),
            max,
        ),
    )?;
    let state_all = gpu.alloc::<f32>(cases.len() * CONV_STATE_ROWS * max)?;
    let out = gpu.alloc::<f32>(cases.len() * max)?;
    let initial = stack(cases.iter().map(|c| &c.state), CONV_STATE_ROWS * max);
    let mut time = Duration::ZERO;
    for _ in 0..2 {
        state_all.write(&initial)?;
        let mut pass = gpu.pass()?;
        for (i, case) in cases.iter().enumerate() {
            case.conv.encode(
                &mut pass,
                x_all.at(i * max * F32),
                state_all.at(i * CONV_STATE_ROWS * max * F32),
                case.residual
                    .as_ref()
                    .map(|_| residual_all.at(i * max * F32)),
                case.output,
                out.at(i * max * F32),
            )?;
        }
        time = pass.finish()?.gpu;
    }
    let (out, states) = (out.read::<f32>(), state_all.read::<f32>());
    let outputs = cases
        .iter()
        .enumerate()
        .map(|(i, c)| out[i * max..i * max + c.x.len()].to_vec())
        .collect();
    let new_states = cases
        .iter()
        .enumerate()
        .map(|(i, c)| {
            let base = i * CONV_STATE_ROWS * max;
            // The kernel lays the state out with the channel count of its own call.
            states[base..base + CONV_STATE_ROWS * c.x.len()].to_vec()
        })
        .collect();
    Ok(ConvRun {
        outputs,
        states: new_states,
        time,
    })
}

/// Concatenates rows, each zero-padded to `stride` values.
fn stack<'r>(rows: impl Iterator<Item = &'r Vec<f32>>, stride: usize) -> Vec<f32> {
    let mut all = Vec::new();
    for row in rows {
        all.extend_from_slice(row);
        all.resize(all.len().next_multiple_of(stride), 0.0);
    }
    all
}

// ---------------------------------------------------------------------------------------
// Fixture
// ---------------------------------------------------------------------------------------

struct Fixture {
    gpu: Gpu,
    ckpt: Arc<Checkpoint>,
    config: Config,
    layers: Vec<usize>,
    golden_dir: PathBuf,
}

fn layer_name(layer: usize, suffix: &str) -> String {
    format!("language_model.model.layers.{layer}.{suffix}")
}

fn conv_weight_name(layer: usize, idx: i32) -> Result<(String, usize)> {
    Ok(match idx {
        0 => (layer_name(layer, "self_attn.k_sconv.conv.weight"), 1024),
        1 => (layer_name(layer, "self_attn.v_sconv.conv.weight"), 1024),
        2 => (layer_name(layer, "attn_sconv.conv.weight"), HIDDEN),
        3 => (layer_name(layer, "mlp_sconv.conv.weight"), HIDDEN),
        other => anyhow::bail!("unknown convolution index {other}"),
    })
}

#[test]
fn blocks_match_the_reference() -> Result<()> {
    if inkling::skip_without_checkpoint("blocks_match_the_reference") {
        return Ok(());
    }
    let gpu = Gpu::new()?;
    let ckpt = Arc::new(Checkpoint::open(&inkling::default_model_dir())?);
    let config = Config::load(&inkling::default_model_dir())?;
    let fixture = Fixture {
        layers: config.text.layer_indices(),
        gpu,
        ckpt,
        config,
        golden_dir: inkling::golden_dir(),
    };
    let weights = Weights::new(&fixture.gpu, &fixture.ckpt)?;
    let kernels = BlockKernels::new(&fixture.gpu, &fixture.config)?;
    let mut all = vec![
        Stats::new("mix"),
        Stats::new("norm"),
        Stats::new("controller"),
        Stats::new("short_conv"),
        Stats::new("conv_state"),
        Stats::new("messages"),
        Stats::new("messages_cpu"),
    ];
    let [mix_stats, norm_stats, ctrl_stats, conv_stats, state_stats, msg_stats, cpu_stats] =
        &mut all[..]
    else {
        unreachable!("seven stats")
    };

    check_golden(
        &fixture,
        &weights,
        &kernels,
        [
            mix_stats,
            norm_stats,
            ctrl_stats,
            conv_stats,
            state_stats,
            msg_stats,
        ],
    )?;
    check_messages_against_cpu(&fixture, &weights, &kernels, cpu_stats)?;

    for stats in &all {
        stats.report();
    }
    for stats in &all {
        ensure!(
            stats.worst <= GATE,
            "{} exceeds the unit gate: {:.3e} > {GATE}",
            stats.block,
            stats.worst
        );
    }
    Ok(())
}

fn check_golden(
    f: &Fixture,
    weights: &Weights,
    kernels: &BlockKernels,
    [mix_stats, norm_stats, ctrl_stats, conv_stats, state_stats, msg_stats]: [&mut Stats; 6],
) -> Result<()> {
    let text = &f.config.text;
    let core = &text.loop_config;

    // Blocks, built once and indexed by layer.
    let n_layers = text.num_hidden_layers;
    let attention_mix = (0..n_layers)
        .map(|l| {
            (l > 0)
                .then(|| Mix::attention_input(kernels, weights, &f.config, l))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let mlp_mix = (0..n_layers)
        .map(|l| Mix::mlp_input(kernels, weights, l))
        .collect::<Result<Vec<_>>>()?;
    let final_mix = Mix::final_input(kernels, weights)?;
    let message_mix = (0..n_layers)
        .map(|l| {
            (core.core_start..core.core_end)
                .contains(&l)
                .then(|| Mix::messages(kernels, weights, &f.config, l))
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    // Every norm input is FP32 except layer 0's, which still holds the BF16 embedding.
    let norms = |l: usize, suffix: &str, input: Precision| {
        Norm::new(
            kernels,
            weights,
            &layer_name(l, suffix),
            input,
            Precision::Bf16,
        )
    };
    let input_norms = (0..n_layers)
        .map(|l| -> Result<Vec<Norm>> {
            if text.layer_is_sliding(l) {
                let input = if l == 0 {
                    Precision::Bf16
                } else {
                    Precision::Fp32
                };
                Ok(vec![norms(l, "input_layernorm.weight", input)?])
            } else {
                ["q", "k", "v"]
                    .iter()
                    .map(|p| norms(l, &format!("{p}_input_layernorm.weight"), Precision::Fp32))
                    .collect()
            }
        })
        .collect::<Result<Vec<_>>>()?;
    let post_norms = (0..n_layers)
        .map(|l| norms(l, "post_attention_layernorm.weight", Precision::Fp32))
        .collect::<Result<Vec<_>>>()?;
    // The golden `hidden` is the final norm before the model casts it to BF16 (the dump calls
    // `model.norm` on the FP32 mix output directly), so the oracle comparison is unrounded.
    let final_norm = Norm::new(
        kernels,
        weights,
        "language_model.model.norm.weight",
        Precision::Fp32,
        Precision::Fp32,
    )?;
    let controllers = (0..n_layers)
        .map(|l| {
            if (core.core_start..core.core_end).contains(&l) {
                ControllerSite::ALL
                    .iter()
                    .map(|&site| {
                        Controllers::new(
                            kernels,
                            weights,
                            l,
                            &[ControllerSpec {
                                site,
                                x_row: 0,
                                message_row: 0,
                                out_row: 0,
                            }],
                        )
                    })
                    .collect::<Result<Vec<_>>>()
            } else {
                Ok(Vec::new())
            }
        })
        .collect::<Result<Vec<_>>>()?;
    // The same controllers, the three attention sites in one dispatch pair; and the q/k/v
    // norms of global layers in one dispatch.
    let controllers3 = (0..n_layers)
        .map(|l| {
            (core.core_start..core.core_end)
                .contains(&l)
                .then(|| {
                    let spec = |site, i| ControllerSpec {
                        site,
                        x_row: i,
                        message_row: i,
                        out_row: i,
                    };
                    Controllers::new(
                        kernels,
                        weights,
                        l,
                        &[
                            spec(ControllerSite::Attn, 0),
                            spec(ControllerSite::K, 1),
                            spec(ControllerSite::V, 2),
                        ],
                    )
                })
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let norm_sets = (0..n_layers)
        .map(|l| {
            (!text.layer_is_sliding(l))
                .then(|| {
                    let names: Vec<String> = ["q", "k", "v"]
                        .iter()
                        .map(|p| layer_name(l, &format!("{p}_input_layernorm.weight")))
                        .collect();
                    let rows: Vec<NormRow> = names
                        .iter()
                        .enumerate()
                        .map(|(i, name)| NormRow {
                            weight_name: name,
                            src_row: i,
                            out_row: i,
                            input: Precision::Fp32,
                            output: Precision::Bf16,
                        })
                        .collect();
                    NormSet::new(kernels, weights, &rows)
                })
                .transpose()
        })
        .collect::<Result<Vec<_>>>()?;
    let mut convs: Vec<Vec<Option<ShortConv>>> = Vec::new();
    for l in 0..n_layers {
        let mut row = Vec::new();
        for idx in 0..4 {
            // Global layers run the dynamic convolution on k and v instead.
            if idx < 2 && !text.layer_is_sliding(l) {
                row.push(None);
                continue;
            }
            let (name, channels) = conv_weight_name(l, idx)?;
            row.push(Some(ShortConv::new(kernels, weights, &name, channels)?));
        }
        convs.push(row);
    }

    for name in NAMES {
        let base = Golden::open(&f.golden_dir.join(format!("{name}.safetensors")))
            .with_context(|| format!("opening golden {name}"))?;
        let trace = Golden::open_tensors(&f.golden_dir.join(format!("{name}.trace.safetensors")))
            .with_context(|| format!("opening trace {name}"))?;
        let n_prompt = base.meta().n_prompt;
        let steps = [0, 1, n_prompt, n_prompt + 8];
        let mut previous_conv: Option<(usize, Vec<ConvResult>)> = None;

        for step in steps {
            let s = Step {
                base: &base,
                trace: &trace,
                step,
            };

            // --- mixes --------------------------------------------------------------
            let mut cases = Vec::new();
            for visit in 0..VISITS {
                let layer = f.layers[visit];
                let (attention_site, mlp_site) = if layer == 0 {
                    (None, "resid0")
                } else {
                    (Some("resid0"), "resid1")
                };
                if let (Some(site), Some(mix)) = (attention_site, &attention_mix[layer]) {
                    cases.push(load_mix(&s, visit, site, mix)?);
                }
                cases.push(load_mix(&s, visit, mlp_site, &mlp_mix[layer])?);
            }
            cases.push(MixCase {
                mix: &final_mix,
                blocks: s.trace(VISITS, "final.blocks")?,
                partial: s.trace(VISITS, "final.partial")?,
                want: s.trace(VISITS, "final.out")?,
            });
            score_mixes(&f.gpu, &cases, mix_stats)?;

            // --- norms --------------------------------------------------------------
            let mut cases = Vec::new();
            for visit in 0..VISITS {
                let layer = f.layers[visit];
                let global = !text.layer_is_sliding(layer);
                let mlp_site = if layer == 0 { "resid0" } else { "resid1" };
                let with_messages = MESSAGE_VISITS.contains(&visit);
                for (row, field) in ["attn_q_in", "attn_k_in", "attn_v_in"].iter().enumerate() {
                    if !global && row > 0 {
                        break;
                    }
                    let x = if with_messages {
                        s.trace(visit, &format!("ctrl{row}.out"))?
                    } else if layer == 0 {
                        s.base(visit, "x_in")?
                    } else {
                        s.trace(visit, "resid0.out")?[row * HIDDEN..(row + 1) * HIDDEN].to_vec()
                    };
                    cases.push(NormCase {
                        norm: &input_norms[layer][if global { row } else { 0 }],
                        x,
                        want: s.base(visit, field)?,
                    });
                }
                let x = if with_messages {
                    s.trace(visit, "ctrl3.out")?
                } else {
                    s.trace(visit, &format!("{mlp_site}.out"))?
                };
                cases.push(NormCase {
                    norm: &post_norms[layer],
                    x,
                    want: s.base(visit, "mlp_in")?,
                });
            }
            cases.push(NormCase {
                norm: &final_norm,
                x: s.trace(VISITS, "final.out")?,
                want: base.f32(&format!("s{step}.hidden"))?,
            });
            let (outputs, time) = run_norms(&f.gpu, &cases)?;
            for (case, got) in cases.iter().zip(&outputs) {
                norm_stats.record(got, &case.want);
            }
            norm_stats.time(time, cases.len());

            // --- controllers --------------------------------------------------------
            let mut cases = Vec::new();
            for visit in MESSAGE_VISITS {
                let layer = f.layers[visit];
                for (i, controller) in controllers[layer].iter().enumerate() {
                    cases.push(ControllerCase {
                        controller,
                        x: s.trace(visit, &format!("ctrl{i}.x"))?,
                        message: s.trace(visit, &format!("ctrl{i}.message"))?,
                        want: s.trace(visit, &format!("ctrl{i}.out"))?,
                    });
                }
            }
            let (outputs, time) = run_controllers(&f.gpu, &cases)?;
            for (case, got) in cases.iter().zip(&outputs) {
                ctrl_stats.record(got, &case.want);
            }
            ctrl_stats.time(time, cases.len());

            // Three sites in one dispatch pair.
            for visit in MESSAGE_VISITS {
                let controllers = controllers3[f.layers[visit]]
                    .as_ref()
                    .context("a message visit without controllers")?;
                let rows = |field: &str| -> Result<Vec<f32>> {
                    let mut all = Vec::new();
                    for i in 0..3 {
                        all.extend(s.trace(visit, &format!("ctrl{i}.{field}"))?);
                    }
                    Ok(all)
                };
                let (x, message) = (
                    alloc_with(&f.gpu, &rows("x")?)?,
                    alloc_with(&f.gpu, &rows("message")?)?,
                );
                let out = f.gpu.alloc::<f32>(3 * HIDDEN)?;
                let mut pass = f.gpu.pass()?;
                controllers.encode(&mut pass, x.at(0), message.at(0), out.at(0))?;
                pass.finish()?;
                let got = out.read::<f32>();
                ctrl_stats.record(&got, &rows("out")?);
            }

            // The q/k/v norms of global layers in one dispatch.
            for visit in 0..VISITS {
                let layer = f.layers[visit];
                let Some(set) = &norm_sets[layer] else {
                    continue;
                };
                if MESSAGE_VISITS.contains(&visit) {
                    continue;
                }
                let x = alloc_with(&f.gpu, &s.trace(visit, "resid0.out")?)?;
                let out = f.gpu.alloc::<f32>(3 * HIDDEN)?;
                let mut pass = f.gpu.pass()?;
                set.encode(&mut pass, x.at(0), out.at(0))?;
                pass.finish()?;
                let want: Vec<f32> = ["attn_q_in", "attn_k_in", "attn_v_in"]
                    .iter()
                    .map(|field| s.base(visit, field))
                    .collect::<Result<Vec<_>>>()?
                    .concat();
                norm_stats.record(&out.read::<f32>(), &want);
            }

            // --- short convolutions -------------------------------------------------
            let mut cases = Vec::new();
            for visit in 0..VISITS {
                let layer = f.layers[visit];
                for site in 0..4 {
                    if !s.has(visit, &format!("sconv{site}.x")) {
                        continue;
                    }
                    let idx = s.trace_i32(visit, &format!("sconv{site}.idx"))?[0];
                    let conv = convs[layer][idx as usize].as_ref().with_context(|| {
                        format!("layer {layer} has no static convolution {idx}")
                    })?;
                    let residual_key = format!("sconv{site}.residual");
                    cases.push(ConvCase {
                        conv,
                        x: s.trace(visit, &format!("sconv{site}.x"))?,
                        state: s.trace(visit, &format!("sconv{site}.state"))?,
                        residual: s
                            .has(visit, &residual_key)
                            .then(|| s.trace(visit, &residual_key))
                            .transpose()?,
                        // Only the attention-side convolution (idx 2) stays FP32.
                        output: if idx == 2 {
                            Precision::Fp32
                        } else {
                            Precision::Bf16
                        },
                        want_out: s.trace(visit, &format!("sconv{site}.out"))?,
                        visit,
                        site,
                    });
                }
            }
            let run = run_convs(&f.gpu, &cases)?;
            conv_stats.time(run.time, cases.len());
            let mut results = Vec::new();
            for ((case, got), state) in cases.iter().zip(&run.outputs).zip(run.states) {
                conv_stats.record(got, &case.want_out);
                // The advanced state is the old state shifted by one row with `x` appended.
                let channels = case.x.len();
                let mut expected = case.state[channels..].to_vec();
                expected.extend_from_slice(&case.x);
                ensure!(
                    state == expected,
                    "state of visit {} site {} is wrong",
                    case.visit,
                    case.site
                );
                results.push(ConvResult {
                    visit: case.visit,
                    site: case.site,
                    state,
                });
            }
            // Teacher forcing: the state after step k is the state recorded at step k + 1.
            if let Some((prev_step, prev)) = previous_conv.take() {
                if prev_step + 1 == step {
                    for r in prev {
                        let key = format!("sconv{}.state", r.site);
                        let next = s.trace(r.visit, &key)?;
                        state_stats.record(&r.state, &next);
                    }
                }
            }
            previous_conv = Some((step, results));

            // --- message bank -------------------------------------------------------
            let mut cases = Vec::new();
            for visit in MESSAGE_VISITS {
                let layer = f.layers[visit];
                // Bank = [last block saved inside the core during the previous pass,
                // the partial leaving that pass].
                let (saved, last) = if visit < 30 { (12, 17) } else { (24, 29) };
                let mix = message_mix[layer]
                    .as_ref()
                    .context("message mix of a core layer")?;
                cases.push(MixCase {
                    mix,
                    blocks: s.base(saved, "x_in")?,
                    partial: s.base(last, "x_out")?,
                    want: (0..MESSAGE_QUERIES)
                        .map(|i| s.trace(visit, &format!("ctrl{i}.message")))
                        .collect::<Result<Vec<_>>>()?
                        .concat(),
                });
            }
            score_mixes(&f.gpu, &cases, msg_stats)?;
        }
    }
    Ok(())
}

struct ConvResult {
    visit: usize,
    site: usize,
    state: Vec<f32>,
}

impl Step<'_> {
    fn trace_i32(&self, visit: usize, name: &str) -> Result<Vec<i32>> {
        self.trace.i32(&visit_key(self.step, visit, name))
    }
}

fn load_mix<'m>(s: &Step, visit: usize, site: &str, mix: &'m Mix<'m>) -> Result<MixCase<'m>> {
    let blocks_key = format!("{site}.blocks");
    Ok(MixCase {
        mix,
        blocks: if s.has(visit, &blocks_key) {
            s.trace(visit, &blocks_key)?
        } else {
            Vec::new()
        },
        partial: s.trace(visit, &format!("{site}.partial"))?,
        want: s.trace(visit, &format!("{site}.out"))?,
    })
}

// ---------------------------------------------------------------------------------------
// Message bank against a plain implementation
// ---------------------------------------------------------------------------------------

/// Plain double-precision bank readout: RMS-normalise the states, softmax of
/// `query . state / sqrt(H)` over the states, weighted sum of the normalised states.
fn bank_readout(states: &[Vec<f32>], queries: &[f32]) -> Vec<f32> {
    let bank: Vec<Vec<f64>> = states
        .iter()
        .map(|s| {
            let mean_square = s.iter().map(|&v| f64::from(v).powi(2)).sum::<f64>() / HIDDEN as f64;
            let inverse = 1.0 / (mean_square + 1e-6).sqrt();
            s.iter().map(|&v| f64::from(v) * inverse).collect()
        })
        .collect();
    let mut out = Vec::new();
    for query in queries.chunks(HIDDEN) {
        let scores: Vec<f64> = bank
            .iter()
            .map(|b| {
                b.iter()
                    .zip(query)
                    .map(|(&k, &q)| k * f64::from(q))
                    .sum::<f64>()
                    / (HIDDEN as f64).sqrt()
            })
            .collect();
        let top = scores.iter().copied().fold(f64::NEG_INFINITY, f64::max);
        let exp: Vec<f64> = scores.iter().map(|s| (s - top).exp()).collect();
        let total: f64 = exp.iter().sum();
        for i in 0..HIDDEN {
            out.push(
                (bank
                    .iter()
                    .zip(&exp)
                    .map(|(b, e)| e / total * b[i])
                    .sum::<f64>()) as f32,
            );
        }
    }
    out
}

fn check_messages_against_cpu(
    f: &Fixture,
    weights: &Weights,
    kernels: &BlockKernels,
    stats: &mut Stats,
) -> Result<()> {
    let queries_bytes = f.ckpt.bytes("language_model.model.message_queries")?;
    let queries: Vec<f32> = queries_bytes
        .chunks_exact(4)
        .map(|c| f32::from_le_bytes([c[0], c[1], c[2], c[3]]))
        .collect();
    let core = &f.config.text.loop_config;
    let per_layer = MESSAGE_QUERIES * HIDDEN;
    let mut seed = 0x2545_F491_4F6C_DD1Du64;
    let mut random = move || {
        seed ^= seed << 13;
        seed ^= seed >> 7;
        seed ^= seed << 17;
        // Uniform in [-1, 1): a few large channels like real residual streams.
        let v = (seed >> 11) as f64 / (1u64 << 53) as f64 * 2.0 - 1.0;
        (v * if seed.is_multiple_of(97) { 40.0 } else { 3.0 }) as f32
    };
    let mixes = (core.core_start..core.core_end)
        .map(|l| Mix::messages(kernels, weights, &f.config, l))
        .collect::<Result<Vec<_>>>()?;
    let mut cases = Vec::new();
    for (mix, layer_queries) in mixes.iter().zip(queries.chunks(per_layer)) {
        for n_states in [1, 2, 3, 5, MAX_STATES] {
            let states: Vec<Vec<f32>> = (0..n_states)
                .map(|_| (0..HIDDEN).map(|_| random()).collect())
                .collect();
            cases.push(MixCase {
                mix,
                blocks: states[..n_states - 1].concat(),
                partial: states[n_states - 1].clone(),
                want: bank_readout(&states, layer_queries),
            });
        }
    }
    score_mixes(&f.gpu, &cases, stats)
}
