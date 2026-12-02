//! Long-context prefill attention probe (ignored by default; T803): the tiled kernel and candidates
//! on synthetic caches, timing and agreement with the baseline kernel. The shader is read from disk at run
//! time. The reference is `pat_1_32` (one token block per group, the layout of the kernel it replaced; bit-identical
//! to it); PROBE_KERNELS="name:tokens_per_group:threads,..." lists the others (default: the production kernel).
//! Run: cargo test --release --test probe_attn -- --ignored --nocapture
use inkling::gpu::{Buffer, Gpu};

fn rng(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 40) as f32) / 8388608.0 - 1.0
}

fn bf16_bits(x: f32) -> u16 {
    ((x.to_bits() + 0x8000) >> 16) as u16
}

fn to_half_bits(x: f32) -> u16 {
    // via bf16-valued floats: values are small, build an IEEE half by hand (normal range only, flush tiny)
    let b = x.to_bits();
    let sign = ((b >> 16) & 0x8000) as u16;
    let exp = ((b >> 23) & 0xff) as i32 - 127 + 15;
    let man = (b >> 13) & 0x3ff;
    if exp <= 0 {
        return sign;
    }
    if exp >= 31 {
        return sign | 0x7bff;
    }
    sign | ((exp as u16) << 10) | man as u16
}

#[test]
#[ignore = "measurement probe: needs the GPU to itself"]
fn long_context_attention() {
    let gpu = Gpu::new().unwrap();
    let src = std::fs::read_to_string(concat!(
        env!("CARGO_MANIFEST_DIR"),
        "/shaders/attention.metal"
    ))
    .unwrap();
    let defs = std::env::var("PROBE_DEFS")
        .unwrap_or_default()
        .split(',')
        .filter(|d| !d.is_empty())
        .map(|d| format!("#define {}\n", d.replace('=', " ")))
        .collect::<String>();
    let lib = gpu.library(&(defs + &src)).unwrap();
    let spec =
        std::env::var("PROBE_KERNELS").unwrap_or_else(|_| "prefill_attention_tiled:24:288".into());
    let mut variants: Vec<(String, usize, usize)> = vec![("pat_1_32".into(), 8, 96)];
    for item in spec.split(',') {
        let f: Vec<&str> = item.split(':').collect();
        if f[0] != "pat_1_32" {
            variants.push((f[0].into(), f[1].parse().unwrap(), f[2].parse().unwrap()));
        }
    }
    let context: usize = std::env::var("PROBE_CTX")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(15000);
    let tokens = 1024usize;
    let proj_stride = 8600usize;
    let mut st = 0x9e3779b97f4a7c15u64;
    let heads_q: Vec<u16> = (0..(tokens + 16) * 3072)
        .map(|_| to_half_bits(bf16_f(rng(&mut st) * 0.35)))
        .collect();
    let proj: Vec<f32> = (0..tokens * proj_stride).map(|_| rng(&mut st)).collect();
    let rel_cols = 1024usize;
    let rel_mask: Vec<u16> = (0..tokens * 24 * rel_cols)
        .map(|_| bf16_bits(rng(&mut st) * 2.0))
        .collect();
    let rows = context + tokens;
    let keys: Vec<u16> = (0..rows * 1024).map(|_| bf16_bits(rng(&mut st))).collect();
    let values: Vec<u16> = (0..rows * 1024).map(|_| bf16_bits(rng(&mut st))).collect();
    let mk16 = |d: &[u16]| {
        let b = gpu.alloc::<u16>(d.len()).unwrap();
        b.write(d).unwrap();
        b
    };
    let (qb, mb, kb, vb) = (mk16(&heads_q), mk16(&rel_mask), mk16(&keys), mk16(&values));
    let pb: Buffer = gpu.alloc::<f32>(proj.len()).unwrap();
    pb.write(&proj).unwrap();
    let scale = (128f64).powf(-0.5) as f32;
    for (label, window, append_row) in [
        ("global", 0u32, context as u32),
        ("sliding", 1024u32, 2048u32),
    ] {
        let mut reference: Option<Vec<f32>> = None;
        for (name, tq, threads) in &variants {
            let kernel = lib.kernel(name, 7).unwrap();
            let out = gpu.alloc::<f32>(tokens * 3072).unwrap();
            let mut best = f64::MAX;
            for _ in 0..4 {
                let mut pass = gpu.pass().unwrap();
                pass.dispatch(
                    &kernel,
                    &[
                        qb.at(0),
                        mb.at(0),
                        pb.at(8576 * 4),
                        pb.at(5504 * 4),
                        kb.at(0),
                        vb.at(0),
                        out.at(0),
                    ],
                    &[
                        tokens as u32,
                        append_row,
                        window,
                        rel_cols as u32,
                        scale.to_bits(),
                        proj_stride as u32,
                    ],
                    [8, tokens.div_ceil(*tq), 1],
                    [*threads, 1, 1],
                )
                .unwrap();
                best = best.min(pass.finish().unwrap().gpu.as_secs_f64() * 1e3);
            }
            let result = out.read::<f32>();
            let (diff, equal) = match &reference {
                None => (0.0, tokens * 3072),
                Some(r) => {
                    let (mut n, mut d, mut e) = (0f64, 0f64, 0usize);
                    for (a, b) in result.iter().zip(r) {
                        n += ((a - b) as f64).powi(2);
                        d += (*b as f64).powi(2);
                        e += (a.to_bits() == b.to_bits()) as usize;
                    }
                    ((n / d.max(1e-30)).sqrt(), e)
                }
            };
            let keys_per_row = if window > 0 {
                window as f64
            } else {
                context as f64 + tokens as f64 / 2.0
            };
            let mac = tokens as f64 * keys_per_row * 6144.0;
            println!(
                "{label:8} {name:32} {best:8.2} ms  {:.2} T MAC/s  rel-rms vs baseline {diff:.2e}  bit-equal {:.4}%",
                mac / best / 1e9,
                100.0 * equal as f64 / (tokens * 3072) as f64
            );
            if reference.is_none() {
                reference = Some(result);
            }
        }
    }
}

fn bf16_f(x: f32) -> f32 {
    f32::from_bits((bf16_bits(x) as u32) << 16)
}
