//! Teacher-forced parity of the engine against a golden file: the gates of SPEC section
//! 4, plus an optional sub-block comparison against the trace file to localise a failure.

use std::collections::BTreeMap;
use std::fmt;
use std::path::Path;

use anyhow::{ensure, Context, Result};

use crate::golden::{rel_rms, visit_key, Golden};
use crate::model::blocks::{ControllerSite, HIDDEN};
use crate::model::engine::{Engine, Probe, Want};

/// SPEC section 4 thresholds, calibrated against the reference's own deviation between its
/// code paths (DECISIONS.md D-007, D-008). The worst-case gates catch gross errors only; the
/// token gates and the median are the binding ones.
pub const VISIT_GATE: f64 = 0.5;
/// Twice the reference's own median (0.0385, `tools/ref_noise.py`).
pub const VISIT_MEDIAN_GATE: f64 = 0.077;
pub const ROUTING_IDENTICAL_GATE: f64 = 0.75;
pub const ROUTING_DIFFERENCE_GATE: f64 = 3.0;
/// Token gates are pooled over all goldens of a run (D-010), calibrated on the reference's
/// own deviation over 960 decode steps: agreement 0.98125, one flip at margin > 0.5, largest
/// margin at a flip 0.59.
pub const TOKEN_OVERALL_GATE: f64 = 0.97125;
pub const TOKEN_CONFIDENT_FLIPS_GATE: usize = 3;
pub const TOKEN_FLIP_MARGIN_GATE: f32 = 1.18;
/// Reference margin (top-1 minus top-2 logit) above which the token must always agree.
pub const CONFIDENT_MARGIN: f32 = 0.5;
/// Reported, not gated to this value's precision: the reference differs from itself by up to
/// 15.1 on one top-8 logit (a special token, test set, D-011). Gross-error bound only.
pub const LOGIT_GATE: f64 = 25.0;
/// Unit-gate threshold, used to flag the first deviating sub-block in trace mode.
const UNIT_GATE: f64 = 0.005;

const TOP: usize = 8;

/// One row of the gate table.
#[derive(Debug, Clone)]
pub struct Gate {
    pub name: &'static str,
    pub measured: f64,
    pub threshold: f64,
    /// `true` when larger is better (agreement rates), `false` for errors.
    pub at_least: bool,
}

impl Gate {
    pub fn passed(&self) -> bool {
        !self.measured.is_nan()
            && if self.at_least {
                self.measured >= self.threshold
            } else {
                self.measured <= self.threshold
            }
    }
}

/// Worst error of one kind of sub-block over all traced cases.
#[derive(Debug, Clone)]
pub struct TraceWorst {
    pub error: f64,
    pub at: String,
}

/// Top-1 agreement with the reference on decode steps. Summed over the goldens of a run and
/// gated once: per-golden rates are one token wide and pass or fail by chance (D-010).
#[derive(Debug, Clone, Copy, Default)]
pub struct TokenCounts {
    pub steps: usize,
    pub agree: usize,
    /// Disagreements where the reference margin (top-1 minus top-2) exceeds 0.5.
    pub confident_flips: usize,
    /// Largest reference margin at a disagreement.
    pub worst_flip_margin: f32,
}

impl TokenCounts {
    pub fn add(&mut self, other: &Self) {
        self.steps += other.steps;
        self.agree += other.agree;
        self.confident_flips += other.confident_flips;
        self.worst_flip_margin = self.worst_flip_margin.max(other.worst_flip_margin);
    }

    pub fn passed(&self) -> bool {
        rate(self.agree, self.steps) >= TOKEN_OVERALL_GATE
            && self.confident_flips <= TOKEN_CONFIDENT_FLIPS_GATE
            && self.worst_flip_margin <= TOKEN_FLIP_MARGIN_GATE
    }
}

impl fmt::Display for TokenCounts {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        write!(
            f,
            "{} decode steps, top-1 agreement {:.5} (>= {TOKEN_OVERALL_GATE}), flips at margin > 0.5: {} (<= {TOKEN_CONFIDENT_FLIPS_GATE}), largest margin at a flip {:.2} (<= {TOKEN_FLIP_MARGIN_GATE})",
            self.steps,
            rate(self.agree, self.steps),
            self.confident_flips,
            self.worst_flip_margin
        )
    }
}

#[derive(Debug, Clone)]
pub struct ParityReport {
    pub golden: String,
    pub steps: usize,
    pub recorded_steps: usize,
    pub gates: Vec<Gate>,
    /// Token agreement on the decode steps; gated pooled over a run, see [`TokenCounts`].
    pub tokens: TokenCounts,
    /// First (step, visit, tensor) that broke a gate, in execution order.
    pub first_failure: Option<String>,
    /// Sub-block comparison (trace mode only): worst error per tensor kind, and the first
    /// sub-block above the unit gate.
    pub trace: Option<BTreeMap<&'static str, TraceWorst>>,
    pub first_trace_deviation: Option<String>,
}

impl ParityReport {
    pub fn passed(&self) -> bool {
        self.gates.iter().all(Gate::passed)
    }
}

impl fmt::Display for ParityReport {
    fn fmt(&self, f: &mut fmt::Formatter<'_>) -> fmt::Result {
        writeln!(
            f,
            "parity {}: {} steps, {} recorded",
            self.golden, self.steps, self.recorded_steps
        )?;
        writeln!(
            f,
            "  {:<34} {:>12} {:>10}  result",
            "gate", "measured", "threshold"
        )?;
        for g in &self.gates {
            let cmp = if g.at_least { ">=" } else { "<=" };
            writeln!(
                f,
                "  {:<34} {:>12.5} {:>7} {:.3}  {}",
                g.name,
                g.measured,
                cmp,
                g.threshold,
                if g.passed() { "PASS" } else { "FAIL" }
            )?;
        }
        writeln!(f, "  tokens: {}", self.tokens)?;
        if let Some(first) = &self.first_failure {
            writeln!(f, "  first failure: {first}")?;
        }
        if let Some(trace) = &self.trace {
            writeln!(
                f,
                "  sub-blocks against the trace (worst rel RMS, unit gate {UNIT_GATE}):"
            )?;
            for (name, worst) in trace {
                writeln!(f, "    {name:<14} {:.3e}  at {}", worst.error, worst.at)?;
            }
            match &self.first_trace_deviation {
                Some(first) => writeln!(f, "  first sub-block above the unit gate: {first}")?,
                None => writeln!(f, "  every traced sub-block is within the unit gate")?,
            }
        }
        Ok(())
    }
}

fn note(failure: &mut Option<String>, text: String) {
    failure.get_or_insert(text);
}

/// Fraction of `count` that is `part`, 1 when there is nothing to count.
fn rate(part: usize, count: usize) -> f64 {
    if count == 0 {
        1.0
    } else {
        part as f64 / count as f64
    }
}

/// Tensors to compare in a visit, in execution order: the probe, the trace key and the label
/// of its kind. `messages` and the layer decide which exist.
fn trace_plan(layer: usize, sliding: bool, messages: bool) -> Vec<(Probe, String, &'static str)> {
    let mut plan = Vec::new();
    if layer > 0 {
        plan.push((Probe::AttentionMix, "resid0.out".to_owned(), "attn mix"));
    }
    if messages {
        for (n, site) in ControllerSite::ALL[..3].iter().enumerate() {
            plan.push((
                Probe::Controller(*site),
                format!("ctrl{n}.out"),
                "controller",
            ));
        }
    }
    for (probe, key, label) in [
        (Probe::ProjK, "proj_k.out", "projection"),
        (Probe::ProjV, "proj_v.out", "projection"),
    ] {
        plan.push((probe, key.to_owned(), label));
    }
    let (conv_k, conv_v) = if sliding {
        ("sconv0.out", "sconv1.out")
    } else {
        ("dsconv0.out", "dsconv1.out")
    };
    plan.push((Probe::ConvK, conv_k.to_owned(), "kv conv"));
    plan.push((Probe::ConvV, conv_v.to_owned(), "kv conv"));
    for (probe, key, label) in [
        (Probe::ProjQ, "proj_q.out", "projection"),
        (Probe::ProjR, "proj_r.out", "projection"),
        (Probe::HeadsK, "heads.k", "heads"),
        (Probe::HeadsV, "heads.v", "heads"),
        // After log scaling, which is where the reference hands q and r to attention.
        (Probe::HeadsQ, "sdpa.q", "heads"),
        (Probe::HeadsR, "mask.rel", "heads"),
        (Probe::Attended, "sdpa.out", "attend"),
        (Probe::ProjGate, "proj_gate.out", "projection"),
        (Probe::ProjO, "proj_o.out", "projection"),
    ] {
        plan.push((probe, key.to_owned(), label));
    }
    let attention_conv = if sliding { "sconv2.out" } else { "sconv0.out" };
    plan.push((
        Probe::AttentionConv,
        attention_conv.to_owned(),
        "layer conv",
    ));
    if messages {
        plan.push((
            Probe::Controller(ControllerSite::Mlp),
            "ctrl3.out".to_owned(),
            "controller",
        ));
    }
    let mlp_mix = if layer > 0 {
        "resid1.out"
    } else {
        "resid0.out"
    };
    plan.push((Probe::MlpMix, mlp_mix.to_owned(), "mlp mix"));
    plan
}

struct TraceCheck {
    worst: BTreeMap<&'static str, TraceWorst>,
    first_deviation: Option<String>,
}

impl TraceCheck {
    fn record(&mut self, label: &'static str, error: f64, at: String) {
        if error > UNIT_GATE && self.first_deviation.is_none() {
            self.first_deviation = Some(format!("{at} (rel RMS {error:.3e})"));
        }
        let worst = self.worst.entry(label).or_insert(TraceWorst {
            error: 0.0,
            at: String::new(),
        });
        if error >= worst.error {
            *worst = TraceWorst { error, at };
        }
    }

    /// Compares every traced sub-block of the visits of `step` (the engine has just run it).
    fn step(
        &mut self,
        engine: &Engine,
        trace: &Golden,
        step: usize,
        visits: &[usize],
    ) -> Result<()> {
        let text = &engine.config().text;
        let core = &text.loop_config;
        for (visit, &layer) in visits.iter().enumerate() {
            let in_core = (core.core_start..core.core_end).contains(&layer);
            // Messages exist for core layers from the second pass on.
            let messages = in_core && visit >= core.core_end;
            for (probe, key, label) in trace_plan(layer, text.layer_is_sliding(layer), messages) {
                let want = trace.f32(&visit_key(step, visit, &key))?;
                let got = engine.probe(visit, probe)?;
                ensure!(
                    got.len() >= want.len(),
                    "s{step} v{visit} {key}: engine has {} values, trace {}",
                    got.len(),
                    want.len()
                );
                let error = rel_rms(&got[..want.len()], &want);
                if std::env::var_os("INKLING_TRACE_VERBOSE").is_some() && visit < 8 {
                    eprintln!("s{step} v{visit} {key:<14} {error:.3e}");
                }
                self.record(label, error, format!("s{step} v{visit} {key}"));
            }
        }
        let want = trace.f32(&visit_key(step, visits.len(), "final.out"))?;
        let error = rel_rms(&engine.final_mix_output(), &want);
        self.record("final mix", error, format!("s{step} final.out"));
        Ok(())
    }
}

/// Runs the golden's tokens through `engine` from an empty state and evaluates the gates.
/// With `trace` (needs a trace-mode engine and `<name>.trace.safetensors` beside the golden)
/// it also compares sub-block outputs.
/// `decode_only` restricts every metric to the steps after the prompt (D-007). With `batched`
/// the prompt up to its last token goes through [`Engine::prefill`] in one call and the metrics
/// count from the last prompt token on (the steps the gates measure anyway); the recorded
/// steps inside the prompt are skipped.
pub fn run(
    engine: &mut Engine,
    golden_path: &Path,
    trace: bool,
    decode_only: bool,
    batched: bool,
) -> Result<ParityReport> {
    let golden = Golden::open(golden_path)?;
    let meta = golden.meta();
    let name = golden_path
        .file_stem()
        .map_or_else(String::new, |s| s.to_string_lossy().into_owned());
    let tokens = golden.i32("tokens")?;
    let top_ids = golden.i32("top_ids")?;
    let top_logits = golden.f32("top_logits")?;
    let steps = top_ids.len() / TOP;
    ensure!(
        tokens.len() > steps && top_logits.len() == top_ids.len(),
        "golden {name}: {} tokens, {steps} steps of top-{TOP}",
        tokens.len()
    );
    let trace_file = if trace {
        let path = golden_path.with_extension("trace.safetensors");
        Some(Golden::open_tensors(&path)?)
    } else {
        None
    };
    let visits = engine.config().text.layer_indices();
    let top_k = engine.top_k();

    let (mut worst_visit, mut worst_visit_at) = (0.0f64, String::new());
    let (mut routed, mut identical, mut worst_extra) = (0usize, 0usize, 0usize);
    let mut counts = TokenCounts::default();
    let (mut worst_logit, mut first_failure) = (0.0f64, None::<String>);
    let mut visit_errors = Vec::new();
    let mut trace_check = TraceCheck {
        worst: BTreeMap::new(),
        first_deviation: None,
    };

    engine.reset()?;
    let decode_only = decode_only || batched;
    let first_step = if batched { meta.n_prompt - 1 } else { 0 };
    if first_step > 0 {
        engine
            .prefill(&tokens[..first_step], Want::Nothing)
            .with_context(|| format!("{name} batched prefill"))?;
    }
    for step in first_step..steps {
        let out = engine
            .step(tokens[step], Want::Logits)
            .with_context(|| format!("{name} step {step}"))?;
        let logits = out.logits.context("engine returned no logits")?;
        let token = out.token.context("engine returned no token")?;
        // Token and logit gates count the decode steps only: predictions at prompt positions
        // are never used, and the reference flips one of them between its own code paths at
        // margin 1.04 (DECISIONS.md D-009).
        let in_decode = step + 1 >= meta.n_prompt;
        if decode_only && !in_decode {
            continue;
        }
        if in_decode {
            counts.steps += 1;
            let top1 = top_ids[step * TOP];
            let margin = top_logits[step * TOP] - top_logits[step * TOP + 1];
            let same = token == top1;
            counts.agree += usize::from(same);
            if !same {
                counts.confident_flips += usize::from(margin > CONFIDENT_MARGIN);
                counts.worst_flip_margin = counts.worst_flip_margin.max(margin);
            }
            for j in 0..TOP {
                let id = usize::try_from(top_ids[step * TOP + j]).context("negative token id")?;
                let diff = f64::from((logits[id] - top_logits[step * TOP + j]).abs());
                if diff > LOGIT_GATE {
                    note(
                        &mut first_failure,
                        format!("s{step} logit of token {id}: {diff:.3} off"),
                    );
                }
                worst_logit = worst_logit.max(diff);
            }
        }

        if !meta.recorded_steps.contains(&step) {
            continue;
        }
        let stream = engine.stream();
        let (indices, _) = engine.routes();
        for visit in 0..visits.len() {
            let got = &stream[(visit + 1) * HIDDEN..(visit + 2) * HIDDEN];
            let want = golden.f32(&visit_key(step, visit, "x_out"))?;
            let error = rel_rms(got, &want);
            visit_errors.push(error);
            if error > VISIT_GATE {
                note(
                    &mut first_failure,
                    format!("s{step} v{visit} x_out: rel RMS {error:.3e}"),
                );
            }
            if error >= worst_visit {
                (worst_visit, worst_visit_at) = (error, format!("s{step} v{visit}"));
            }
            let mut ours = indices[visit * top_k..(visit + 1) * top_k].to_vec();
            let mut theirs = golden.i32(&visit_key(step, visit, "route_idx"))?;
            ours.sort_unstable();
            theirs.sort_unstable();
            let shared = ours.iter().filter(|e| theirs.contains(e)).count();
            routed += 1;
            identical += usize::from(shared == top_k);
            worst_extra = worst_extra.max(top_k - shared);
            if top_k - shared > 1 {
                note(
                    &mut first_failure,
                    format!("s{step} v{visit} route_idx: {ours:?} against {theirs:?}"),
                );
            }
        }
        let embed_error = rel_rms(&stream[..HIDDEN], &golden.f32(&format!("s{step}.embed"))?);
        if embed_error > VISIT_GATE {
            note(
                &mut first_failure,
                format!("s{step} embed: rel RMS {embed_error:.3e}"),
            );
        }
        if let Some(trace_file) = trace_file
            .as_ref()
            .filter(|t| t.has(&visit_key(step, 0, "proj_q.x")))
        {
            trace_check.step(engine, trace_file, step, &visits)?;
        }
    }

    visit_errors.sort_by(f64::total_cmp);
    let median_visit = visit_errors
        .get(visit_errors.len() / 2)
        .copied()
        .unwrap_or(0.0);

    Ok(ParityReport {
        golden: name,
        steps,
        recorded_steps: meta.recorded_steps.len(),
        tokens: counts,
        gates: vec![
            Gate {
                name: "visit x_out rel RMS (worst)",
                measured: worst_visit,
                threshold: VISIT_GATE,
                at_least: false,
            },
            Gate {
                name: "visit x_out rel RMS (median)",
                measured: median_visit,
                threshold: VISIT_MEDIAN_GATE,
                at_least: false,
            },
            Gate {
                name: "routing: visits identical",
                measured: rate(identical, routed),
                threshold: ROUTING_IDENTICAL_GATE,
                at_least: true,
            },
            Gate {
                name: "routing: experts differing (worst)",
                measured: worst_extra as f64,
                threshold: ROUTING_DIFFERENCE_GATE,
                at_least: false,
            },
            Gate {
                name: "logits: max abs diff, top-8",
                measured: worst_logit,
                threshold: LOGIT_GATE,
                at_least: false,
            },
        ],
        first_failure: first_failure.or_else(|| {
            (worst_visit > VISIT_GATE).then(|| format!("worst visit {worst_visit_at}"))
        }),
        trace: trace_file.map(|_| trace_check.worst.clone()),
        first_trace_deviation: trace_check.first_deviation,
    })
}
