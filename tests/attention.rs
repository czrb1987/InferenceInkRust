//! T203 (fused in T401): the attention core against the trace goldens, a CPU reference for
//! windows longer than the goldens ever reach, and timing over a 48-visit chain.

use std::sync::Arc;

use inkling::config::Config;
use inkling::golden::{max_abs_diff, rel_rms, visit_key, Golden};
use inkling::gpu::{Buffer, Gpu, Weights};
use inkling::model::attention::{
    AttentionCore, CoreInputs, CoreOutputs, HeadOutputs, KvWindow, D_REL, HEADS, HEAD_DIM,
    KV_HEADS, KV_ROW,
};
use inkling::weights::Checkpoint;

/// SPEC §4 "Unit" gate.
const UNIT_GATE: f64 = 0.005;
const NAMES: [&str; 3] = ["fridge", "merge", "riddle"];
const VISITS: usize = 48;
/// Cache rows allocated for golden cases (the goldens reach about 50 rows).
const GOLDEN_ROWS: usize = 128;

fn bf16_bits(x: f32) -> u16 {
    let bits = x.to_bits();
    if bits & 0x7F80_0000 == 0x7F80_0000 {
        return (bits >> 16) as u16;
    }
    (bits.wrapping_add(0x7FFF + ((bits >> 16) & 1)) >> 16) as u16
}

fn bf16(x: f32) -> f32 {
    f32::from_bits(u32::from(bf16_bits(x)) << 16)
}

struct Rng(u64);

impl Rng {
    /// Uniform in [-1, 1).
    fn next(&mut self) -> f32 {
        self.0 ^= self.0 << 13;
        self.0 ^= self.0 >> 7;
        self.0 ^= self.0 << 17;
        ((self.0 >> 40) as f32 / (1u64 << 23) as f32) - 1.0
    }

    fn bf16_vec(&mut self, n: usize, amplitude: f32) -> Vec<f32> {
        (0..n).map(|_| bf16(self.next() * amplitude)).collect()
    }
}

fn upload(gpu: &Gpu, data: &[f32]) -> Buffer {
    let buffer = gpu.alloc::<f32>(data.len()).unwrap();
    buffer.write(data).unwrap();
    buffer
}

/// `[rows, 8, 128]` BF16 bit patterns of a `[rows, 8, 128]` BF16-valued array.
fn to_bits(values: &[f32]) -> Vec<u16> {
    values.iter().map(|&x| bf16_bits(x)).collect()
}

/// Trace `[1, 8, S+1, 128]` (trailing sink row) to `[S, 8, 128]` rows.
fn cache_rows(trace: &[f32], rows: usize) -> Vec<f32> {
    let mut out = vec![0.0; rows * KV_ROW];
    for s in 0..rows {
        for h in 0..KV_HEADS {
            let from = (h * (rows + 1) + s) * HEAD_DIM;
            let to = (s * KV_HEADS + h) * HEAD_DIM;
            out[to..to + HEAD_DIM].copy_from_slice(&trace[from..from + HEAD_DIM]);
        }
    }
    out
}

/// Reference mask of one token over `count` rows (the last row is the query), BF16-valued.
fn cpu_mask(rel: &[f32], proj: &[f32], rel_extent: usize, window: usize, count: usize) -> Vec<f32> {
    let mut out = vec![0.0; HEADS * count];
    for h in 0..HEADS {
        for j in 0..count {
            let dist = count - 1 - j;
            out[h * count + j] = if window > 0 && dist >= window {
                bf16(-1e30)
            } else if dist < rel_extent {
                let mut acc = 0.0f32;
                for d in 0..D_REL {
                    acc += rel[h * D_REL + d] * proj[d * rel_extent + dist];
                }
                bf16(acc)
            } else {
                0.0
            };
        }
    }
    out
}

struct CpuAttention<'a> {
    q: &'a [f32],
    rel: &'a [f32],
    proj: &'a [f32],
    sinks: &'a [f32],
    keys: &'a [f32],
    values: &'a [f32],
    first_row: usize,
    count: usize,
    window: usize,
    rel_extent: usize,
}

impl CpuAttention<'_> {
    /// Straightforward softmax attention in f64 over the visible rows plus the sink.
    fn run(&self) -> Vec<f32> {
        let scale = (HEAD_DIM as f64).powf(-0.5);
        let rows = &self.keys[self.first_row * KV_ROW..];
        let mask = cpu_mask(
            self.rel,
            self.proj,
            self.rel_extent,
            self.window,
            self.count,
        );
        let mut out = vec![0.0f32; HEADS * HEAD_DIM];
        for h in 0..HEADS {
            let kv = h / (HEADS / KV_HEADS);
            let mut logits = Vec::with_capacity(self.count + 1);
            for j in 0..self.count {
                let k = &rows[(j * KV_HEADS + kv) * HEAD_DIM..][..HEAD_DIM];
                let dot: f64 = (0..HEAD_DIM)
                    .map(|d| f64::from(self.q[h * HEAD_DIM + d]) * f64::from(k[d]))
                    .sum();
                logits.push(scale * dot + f64::from(mask[h * self.count + j]));
            }
            logits.push(f64::from(self.sinks[h]));
            let max = logits.iter().copied().fold(f64::NEG_INFINITY, f64::max);
            let weights: Vec<f64> = logits.iter().map(|l| (l - max).exp()).collect();
            let total: f64 = weights.iter().sum();
            for d in 0..HEAD_DIM {
                let acc: f64 = (0..self.count)
                    .map(|j| {
                        weights[j]
                            * f64::from(
                                self.values[(self.first_row + j) * KV_ROW + kv * HEAD_DIM + d],
                            )
                    })
                    .sum();
                out[h * HEAD_DIM + d] = bf16((acc / total) as f32);
            }
        }
        out
    }
}

/// Reference head preparation of one token (f64), BF16-rounded like the kernel.
struct CpuHeads {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    r: Vec<f32>,
}

fn cpu_heads(
    input: &[Vec<f32>; 4],
    q_scale: &[f32],
    rel_scale: &[f32],
    config: &Config,
    position: usize,
    global: bool,
) -> CpuHeads {
    let t = &config.text;
    let tau = if global {
        1.0 + f64::from(t.log_scaling_alpha)
            * ((position + 1) as f64 / t.log_scaling_n_floor as f64)
                .max(1.0)
                .ln()
    } else {
        1.0
    };
    let clip = |x: &[f64], threshold: f64| -> Vec<f64> {
        let norm = x.iter().map(|v| v * v).sum::<f64>().sqrt();
        let factor = (threshold / (norm + 1e-6)).min(1.0);
        x.iter().map(|v| v * factor).collect()
    };
    let per_head = |data: &[f32],
                    scale: Option<&[f32]>,
                    width: usize,
                    f: &dyn Fn(&[f64]) -> Vec<f64>| {
        let mut out = Vec::new();
        for (h, chunk) in data.chunks(width).enumerate() {
            let x: Vec<f64> = chunk
                .iter()
                .enumerate()
                .map(|(i, &v)| f64::from(v) * scale.map_or(1.0, |s| f64::from(s[h * width + i])))
                .collect();
            out.extend(f(&x).into_iter().map(|v| bf16(v as f32)));
        }
        out
    };
    let rescale = |v: Vec<f32>| -> Vec<f32> {
        v.into_iter()
            .map(|x| bf16((f64::from(x) * tau) as f32))
            .collect()
    };
    let q = per_head(&input[0], Some(q_scale), HEAD_DIM, &|x| {
        clip(x, f64::from(t.qk_l2_clip_threshold))
    });
    let k = per_head(&input[1], None, HEAD_DIM, &|x| {
        clip(x, f64::from(t.qk_l2_clip_threshold))
    });
    let v = per_head(&input[2], None, HEAD_DIM, &|x| {
        let mean_square = x.iter().map(|v| v * v).sum::<f64>() / HEAD_DIM as f64;
        let factor = 1.0 / (mean_square + f64::from(t.rms_norm_eps)).sqrt();
        x.iter().map(|v| v * factor).collect()
    });
    let r = per_head(&input[3], Some(rel_scale), D_REL, &|x| {
        clip(x, f64::from(t.rel_l2_clip_threshold))
    });
    CpuHeads {
        q: rescale(q),
        k,
        v,
        r: rescale(r),
    }
}

struct Worst {
    prep: f64,
    mask: f64,
    attend: f64,
    gate: f64,
    synthetic: f64,
    cases: usize,
}

/// Raw inputs of one call: the projection outputs (k and v after their convolution).
struct Raw {
    q: Vec<f32>,
    k: Vec<f32>,
    v: Vec<f32>,
    r: Vec<f32>,
    sinks: Vec<f32>,
    gate: Vec<f32>,
}

/// Everything one call of the core leaves behind.
struct CoreRun {
    /// Prepared heads (q, k, v, r).
    heads: [Vec<f32>; 4],
    attended: Vec<f32>,
    gated: Vec<f32>,
    /// The cache buffers after the call, `[rows, 8, 128]` BF16 bits.
    keys: Vec<u16>,
    values: Vec<u16>,
}

struct Rig<'w> {
    gpu: Gpu,
    core: AttentionCore<'w>,
    config: Config,
    checkpoint: Arc<Checkpoint>,
}

impl Rig<'_> {
    fn rel_proj(&self, layer: usize) -> Vec<f32> {
        self.checkpoint
            .bf16_as_f32(&format!(
                "language_model.model.layers.{layer}.self_attn.rel_proj"
            ))
            .unwrap()
    }

    fn scales(&self, layer: usize) -> (Vec<f32>, Vec<f32>) {
        let name = |t: &str| format!("language_model.model.layers.{layer}.self_attn.{t}");
        (
            self.checkpoint.bf16_as_f32(&name("q_scale")).unwrap(),
            self.checkpoint.bf16_as_f32(&name("rel_scale")).unwrap(),
        )
    }

    /// Runs the core. `history_keys`/`history_values` are the cache rows before the window's
    /// last row (BF16-valued, `[last_row, 8, 128]`); the last row is the current token's and
    /// is appended by the kernel.
    fn run_core(
        &self,
        layer: usize,
        position: u32,
        window: KvWindow,
        raw: &Raw,
        history_keys: &[f32],
        history_values: &[f32],
    ) -> CoreRun {
        let g = &self.gpu;
        let rows = window.last_row() as usize + 1;
        assert_eq!(history_keys.len(), (rows - 1) * KV_ROW);
        let (kb, vb) = (
            g.alloc::<u16>(rows * KV_ROW).unwrap(),
            g.alloc::<u16>(rows * KV_ROW).unwrap(),
        );
        if rows > 1 {
            kb.write(&to_bits(history_keys)).unwrap();
            vb.write(&to_bits(history_values)).unwrap();
        }
        let input = [
            upload(g, &raw.q),
            upload(g, &raw.k),
            upload(g, &raw.v),
            upload(g, &raw.r),
            upload(g, &raw.sinks),
            upload(g, &raw.gate),
        ];
        let heads = [
            g.alloc::<f32>(HEADS * HEAD_DIM).unwrap(),
            g.alloc::<f32>(KV_ROW).unwrap(),
            g.alloc::<f32>(KV_ROW).unwrap(),
            g.alloc::<f32>(HEADS * D_REL).unwrap(),
        ];
        let attended = g.alloc::<f32>(HEADS * HEAD_DIM).unwrap();
        let gated = g.alloc::<f32>(HEADS * HEAD_DIM).unwrap();
        let mut pass = g.pass().unwrap();
        self.core
            .encode(
                &mut pass,
                layer,
                position,
                window,
                CoreInputs {
                    q: input[0].at(0),
                    k: input[1].at(0),
                    v: input[2].at(0),
                    r: input[3].at(0),
                    sinks: input[4].at(0),
                    gate: input[5].at(0),
                },
                kb.at(0),
                vb.at(0),
                CoreOutputs {
                    heads: HeadOutputs {
                        q: heads[0].at(0),
                        k: heads[1].at(0),
                        v: heads[2].at(0),
                        r: heads[3].at(0),
                    },
                    attended: attended.at(0),
                    gated: gated.at(0),
                },
            )
            .unwrap();
        pass.finish().unwrap();
        CoreRun {
            heads: [
                heads[0].read(),
                heads[1].read(),
                heads[2].read(),
                heads[3].read(),
            ],
            attended: attended.read(),
            gated: gated.read(),
            keys: kb.read(),
            values: vb.read(),
        }
    }

    /// Head preparation alone: one visible row (the current token), the rest is ignored.
    fn run_prep(&self, layer: usize, position: u32, input: &[Vec<f32>; 4]) -> [Vec<f32>; 4] {
        let raw = Raw {
            q: input[0].clone(),
            k: input[1].clone(),
            v: input[2].clone(),
            r: input[3].clone(),
            sinks: vec![0.0; HEADS],
            gate: vec![0.0; HEADS * HEAD_DIM],
        };
        let window = KvWindow {
            first_row: 0,
            row_count: 1,
        };
        self.run_core(layer, position, window, &raw, &[], &[]).heads
    }
}

fn golden_case(rig: &Rig, trace: &Golden, step: usize, visit: usize, worst: &mut Worst) {
    let layer = rig.config.text.layer_indices()[visit];
    let key = |name: &str| visit_key(step, visit, name);
    let get = |name: &str| trace.f32(&key(name)).unwrap();
    let global = !rig.config.text.layer_is_sliding(layer);
    let (k_in, v_in) = if global {
        (get("dsconv0.out"), get("dsconv1.out"))
    } else {
        (get("sconv0.out"), get("sconv1.out"))
    };
    let tag = format!("step {step} visit {visit} (layer {layer})");

    // K/V from the trace without the trailing zero sink row; the last row is the current
    // token's, which the kernel appends itself.
    let shape = trace.shape(&key("sdpa.k")).unwrap().to_vec();
    let rows = shape[2] - 1;
    assert!(rows <= GOLDEN_ROWS, "{tag}: {rows} rows");
    let keys = cache_rows(&get("sdpa.k"), rows);
    let values = cache_rows(&get("sdpa.v"), rows);
    let mask_with_sink = get("sdpa.mask");
    let sinks: Vec<f32> = (0..HEADS)
        .map(|h| mask_with_sink[(h + 1) * (rows + 1) - 1])
        .collect();
    let rel = get("mask.rel");
    let proj = rig.rel_proj(layer);
    let window = rig.core.window(layer).unwrap() as usize;
    let rel_extent = if window > 0 {
        window
    } else {
        proj.len() / D_REL
    };

    let mask = cpu_mask(&rel, &proj, rel_extent, window, rows);
    let golden_mask = get("mask.out");
    let mask_error = max_abs_diff(&mask, &golden_mask);
    worst.mask = worst.mask.max(mask_error);
    assert!(mask_error == 0.0, "{tag}: CPU mask differs by {mask_error}");

    // The log scaling is 1 below position 8192, so the goldens see the clip and norm only;
    // the tau formula is tested separately.
    let raw = Raw {
        q: get("proj_q.out"),
        k: k_in,
        v: v_in,
        r: get("proj_r.out"),
        sinks,
        gate: get("proj_gate.out"),
    };
    let run = rig.run_core(
        layer,
        u32::try_from(step).unwrap(),
        KvWindow {
            first_row: 0,
            row_count: rows as u32,
        },
        &raw,
        &keys[..(rows - 1) * KV_ROW],
        &values[..(rows - 1) * KV_ROW],
    );

    // Block 1: head preparation.
    let checks = [
        ("q", &run.heads[0], "heads.q"),
        ("k", &run.heads[1], "heads.k"),
        ("v", &run.heads[2], "heads.v"),
        ("r", &run.heads[3], "heads.r"),
        ("sdpa.q", &run.heads[0], "sdpa.q"),
        ("mask.rel", &run.heads[3], "mask.rel"),
    ];
    for (what, got, golden) in checks {
        let error = rel_rms(got, &get(golden));
        worst.prep = worst.prep.max(error);
        assert!(error <= UNIT_GATE, "{tag}: head {what}: rel RMS {error}");
    }

    // Block 2: the appended cache row is the prepared k and v, the rows before it are intact.
    let last = (rows - 1) * KV_ROW;
    assert_eq!(
        &run.keys[last..],
        to_bits(&run.heads[1]).as_slice(),
        "{tag}: appended key row"
    );
    assert_eq!(
        &run.values[last..],
        to_bits(&run.heads[2]).as_slice(),
        "{tag}: appended value row"
    );
    assert_eq!(
        &run.keys[..last],
        to_bits(&keys[..last]).as_slice(),
        "{tag}: keys"
    );
    let error = rel_rms(
        &run.keys[last..]
            .iter()
            .map(|&b| f32::from_bits(u32::from(b) << 16))
            .collect::<Vec<_>>(),
        &keys[last..],
    );
    assert!(
        error <= UNIT_GATE,
        "{tag}: appended key vs trace: rel RMS {error}"
    );

    // Block 3: attention.
    let error = rel_rms(&run.attended, &get("sdpa.out"));
    worst.attend = worst.attend.max(error);
    assert!(error <= UNIT_GATE, "{tag}: attend rel RMS {error}");

    // Block 4: output gate.
    let error = rel_rms(&run.gated, &get("proj_o.x"));
    worst.gate = worst.gate.max(error);
    assert!(error <= UNIT_GATE, "{tag}: gate rel RMS {error}");
    worst.cases += 1;
}

fn golden_cases(rig: &Rig, worst: &mut Worst) {
    let dir = inkling::golden_dir();
    for name in NAMES {
        let meta = Golden::open(&dir.join(format!("{name}.safetensors")))
            .unwrap()
            .meta()
            .clone();
        let trace = Golden::open_tensors(&dir.join(format!("{name}.trace.safetensors"))).unwrap();
        let n = meta.n_prompt;
        for step in [0, 1, n, n + 8] {
            for visit in 0..VISITS {
                golden_case(rig, &trace, step, visit, worst);
            }
        }
    }
}

/// The log scaling against a hand-computed value: at position 16383 (`positions = 16384`),
/// tau = 1 + 0.1 * ln(16384 / 8192) = 1 + 0.1 * ln 2 = 1.0693147180559945. Local layers never
/// scale.
fn tau_case(rig: &Rig) {
    let mut rng = Rng(0x9E37_79B9_7F4A_7C15);
    let input = [
        rng.bf16_vec(HEADS * HEAD_DIM, 2.0),
        rng.bf16_vec(KV_ROW, 2.0),
        rng.bf16_vec(KV_ROW, 2.0),
        rng.bf16_vec(HEADS * D_REL, 2.0),
    ];
    let tau = 1.0 + 0.1 * std::f64::consts::LN_2;
    assert!((tau - 1.069_314_718_055_994_5).abs() < 1e-15);

    let global = 5;
    let base = rig.run_prep(global, 0, &input);
    let scaled = rig.run_prep(global, 16383, &input);
    for (what, i) in [("q", 0), ("r", 3)] {
        let want: Vec<f32> = base[i]
            .iter()
            .map(|&x| (f64::from(x) * tau) as f32)
            .collect();
        let error = rel_rms(&scaled[i], &want);
        assert!(error <= UNIT_GATE, "tau on {what}: rel RMS {error}");
    }
    assert_eq!(scaled[1], base[1], "tau must not touch k");
    assert_eq!(scaled[2], base[2], "tau must not touch v");

    let local = 0;
    assert_eq!(
        rig.run_prep(local, 16383, &input),
        rig.run_prep(local, 0, &input),
        "local layers have no log scaling"
    );

    // And the whole preparation against the f64 reference, at a position with tau > 1.
    for (layer, position) in [(local, 20000), (global, 20000), (global, 5)] {
        let (q_scale, rel_scale) = rig.scales(layer);
        let want = cpu_heads(
            &input,
            &q_scale,
            &rel_scale,
            &rig.config,
            position,
            !rig.config.text.layer_is_sliding(layer),
        );
        let got = rig.run_prep(layer, position as u32, &input);
        for (what, g, w) in [
            ("q", &got[0], &want.q),
            ("k", &got[1], &want.k),
            ("v", &got[2], &want.v),
            ("r", &got[3], &want.r),
        ] {
            let error = rel_rms(g, w);
            assert!(
                error <= UNIT_GATE,
                "layer {layer} position {position}: {what} rel RMS {error}"
            );
        }
    }
}

/// Synthetic windows longer than the goldens: a CPU implementation decides. Rows right at the
/// window edge carry keys aligned with the query, so a window off by one changes the output.
/// The current token's row is prepared by the kernel; the CPU prepares it in f64.
fn window_cases(rig: &Rig, worst: &mut Worst) {
    let mut rng = Rng(0xDEAD_BEEF_CAFE_F00D);
    // (layer, first_row, row_count)
    let cases = [
        (0, 0, 1023),
        (0, 0, 1024),
        (0, 0, 1025),
        (0, 0, 1500),
        (0, 100, 1400),
        (0, 0, 2100),
        (5, 0, 1024),
        (5, 0, 1025),
        (5, 0, 1500),
        (5, 100, 1400),
        (5, 0, 2100),
        // global visits over 4096 rows run the split kernel and the merge (T804)
        (5, 0, 4095),
        (5, 0, 4096),
        (5, 100, 5000),
        (5, 50, 4096),
        (5, 0, 9000),
    ];
    for (layer, first_row, count) in cases {
        let total = first_row + count;
        let mut keys = rng.bf16_vec(total * KV_ROW, 3.0);
        let mut values = rng.bf16_vec(total * KV_ROW, 1.0);
        let raw = Raw {
            q: rng.bf16_vec(HEADS * HEAD_DIM, 3.0),
            k: rng.bf16_vec(KV_ROW, 3.0),
            v: rng.bf16_vec(KV_ROW, 1.0),
            r: rng.bf16_vec(HEADS * D_REL, 1.0),
            sinks: rng.bf16_vec(HEADS, 3.0),
            gate: rng.bf16_vec(HEADS * HEAD_DIM, 3.0),
        };
        let (q_scale, rel_scale) = rig.scales(layer);
        let global = !rig.config.text.layer_is_sliding(layer);
        let position = total - 1;
        let heads = cpu_heads(
            &[raw.q.clone(), raw.k.clone(), raw.v.clone(), raw.r.clone()],
            &q_scale,
            &rel_scale,
            &rig.config,
            position,
            global,
        );
        // Align KV head 0's keys with query head 0 at distances around the window edge.
        for dist in [1022, 1023, 1024, 1025] {
            if dist < count {
                let row = first_row + count - 1 - dist;
                for d in 0..HEAD_DIM {
                    keys[row * KV_ROW + d] = bf16(heads.q[d]);
                }
            }
        }
        // The current token's row, as the kernel is supposed to prepare it.
        keys[(total - 1) * KV_ROW..].copy_from_slice(&heads.k);
        values[(total - 1) * KV_ROW..].copy_from_slice(&heads.v);
        let proj = rig.rel_proj(layer);
        let window = rig.core.window(layer).unwrap() as usize;
        let rel_extent = if window > 0 {
            window
        } else {
            proj.len() / D_REL
        };
        let want = CpuAttention {
            q: &heads.q,
            rel: &heads.r,
            proj: &proj,
            sinks: &raw.sinks,
            keys: &keys,
            values: &values,
            first_row,
            count,
            window,
            rel_extent,
        }
        .run();
        let run = rig.run_core(
            layer,
            position as u32,
            KvWindow {
                first_row: first_row as u32,
                row_count: count as u32,
            },
            &raw,
            &keys[..(total - 1) * KV_ROW],
            &values[..(total - 1) * KV_ROW],
        );
        let error = rel_rms(&run.attended, &want);
        worst.synthetic = worst.synthetic.max(error);
        assert!(
            error <= UNIT_GATE,
            "layer {layer} first_row {first_row} rows {count}: rel RMS {error}"
        );
    }
}

/// Microseconds per call over a chain of 48 calls in one pass (best of 7, other agents share
/// the GPU so the numbers are noisy).
fn timings(rig: &Rig) {
    let g = &rig.gpu;
    let mut rng = Rng(7);
    let runs = 7;
    let best = |f: &dyn Fn() -> f64| (0..runs).map(|_| f()).fold(f64::INFINITY, f64::min);

    let raw = [
        upload(g, &rng.bf16_vec(HEADS * HEAD_DIM, 3.0)),
        upload(g, &rng.bf16_vec(KV_ROW, 3.0)),
        upload(g, &rng.bf16_vec(KV_ROW, 1.0)),
        upload(g, &rng.bf16_vec(HEADS * D_REL, 1.0)),
        upload(g, &rng.bf16_vec(HEADS, 3.0)),
        upload(g, &rng.bf16_vec(HEADS * HEAD_DIM, 3.0)),
    ];
    let heads = [
        g.alloc::<f32>(HEADS * HEAD_DIM).unwrap(),
        g.alloc::<f32>(KV_ROW).unwrap(),
        g.alloc::<f32>(KV_ROW).unwrap(),
        g.alloc::<f32>(HEADS * D_REL).unwrap(),
    ];
    let attended = g.alloc::<f32>(HEADS * HEAD_DIM).unwrap();
    let gated = g.alloc::<f32>(HEADS * HEAD_DIM).unwrap();
    let keys: Vec<Buffer> = (0..VISITS)
        .map(|_| g.alloc::<u16>(2100 * KV_ROW).unwrap())
        .collect();
    let values: Vec<Buffer> = (0..VISITS)
        .map(|_| g.alloc::<u16>(2100 * KV_ROW).unwrap())
        .collect();
    for (buffers, amplitude) in [(&keys, 3.0), (&values, 1.0)] {
        let data = to_bits(&rng.bf16_vec(2100 * KV_ROW, amplitude));
        for b in buffers {
            b.write(&data).unwrap();
        }
    }
    let mut line = String::new();
    for (label, layer) in [("local", 0), ("global", 5)] {
        for rows in [1u32, 64, 1024] {
            let us = best(&|| {
                let mut pass = g.pass().unwrap();
                for visit in 0..VISITS {
                    rig.core
                        .encode(
                            &mut pass,
                            layer,
                            100,
                            KvWindow {
                                first_row: 0,
                                row_count: rows,
                            },
                            CoreInputs {
                                q: raw[0].at(0),
                                k: raw[1].at(0),
                                v: raw[2].at(0),
                                r: raw[3].at(0),
                                sinks: raw[4].at(0),
                                gate: raw[5].at(0),
                            },
                            keys[visit].at(0),
                            values[visit].at(0),
                            CoreOutputs {
                                heads: HeadOutputs {
                                    q: heads[0].at(0),
                                    k: heads[1].at(0),
                                    v: heads[2].at(0),
                                    r: heads[3].at(0),
                                },
                                attended: attended.at(0),
                                gated: gated.at(0),
                            },
                        )
                        .unwrap();
                }
                pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / VISITS as f64
            });
            line.push_str(&format!(" {label} S={rows}: {us:.1}"));
        }
    }
    println!("timing AttentionCore (us/call, 48-chain, best of {runs}):{line}");
}

#[test]
fn attention_core() {
    if inkling::skip_without_checkpoint("attention_core") {
        return;
    }
    let gpu = Gpu::new().unwrap();
    let model_dir = inkling::default_model_dir();
    let checkpoint = Arc::new(Checkpoint::open(&model_dir).unwrap());
    let config = Config::load(&model_dir).unwrap();
    let weights = Weights::new(&gpu, &checkpoint).unwrap();
    let rig = Rig {
        core: AttentionCore::new(&gpu, &weights, &config).unwrap(),
        gpu,
        config,
        checkpoint,
    };
    let mut worst = Worst {
        prep: 0.0,
        mask: 0.0,
        attend: 0.0,
        gate: 0.0,
        synthetic: 0.0,
        cases: 0,
    };

    golden_cases(&rig, &mut worst);
    tau_case(&rig);
    window_cases(&rig, &mut worst);

    println!(
        "summary: {} golden cases; worst rel RMS: head preparation {:.3e}, mask (max abs diff) \
         {:.3e}, attention {:.3e}, output gate {:.3e}, synthetic windows {:.3e} (gate {UNIT_GATE})",
        worst.cases, worst.prep, worst.mask, worst.attend, worst.gate, worst.synthetic
    );
    timings(&rig);
}
