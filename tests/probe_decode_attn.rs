//! Decode attention probe at long context (ignored by default; T804): `attention_core` and candidates on a
//! synthetic cache, one visit's GPU time at PROBE_ROWS rows (default 30 000), and the agreement of the
//! outputs with the first kernel listed. The shader is read from disk at run time (PROBE_SHADER overrides the
//! path, for ablation copies). PROBE_KERNELS="name:groups_x:threads,..." (default: attention_core:24:1024; the
//! first entry is the reference).
//! Run: cargo test --release --test probe_decode_attn -- --ignored --nocapture
use inkling::gpu::Gpu;

fn rng(state: &mut u64) -> f32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    ((*state >> 40) as f32) / 8388608.0 - 1.0
}

fn bf16_bits(x: f32) -> u16 {
    ((x.to_bits() + 0x8000) >> 16) as u16
}

#[test]
#[ignore = "measurement probe: needs the GPU to itself"]
fn decode_attention() {
    let gpu = Gpu::new().unwrap();
    let path = std::env::var("PROBE_SHADER")
        .unwrap_or_else(|_| concat!(env!("CARGO_MANIFEST_DIR"), "/shaders/attention.metal").into());
    let src = std::fs::read_to_string(path).unwrap();
    let lib = gpu.library(&src).unwrap();
    let spec = std::env::var("PROBE_KERNELS").unwrap_or_else(|_| "attention_core:24:1024".into());
    let rows: usize = std::env::var("PROBE_ROWS")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(30000);
    let window: u32 = std::env::var("PROBE_WINDOW")
        .ok()
        .and_then(|v| v.parse().ok())
        .unwrap_or(0);
    let rel_extent = 1024usize;
    let mut st = 0x9e3779b97f4a7c15u64;
    let mut f32buf = |n: usize, scale: f32| {
        let v: Vec<f32> = (0..n).map(|_| rng(&mut st) * scale).collect();
        let b = gpu.alloc::<f32>(n).unwrap();
        b.write(&v).unwrap();
        b
    };
    let q = f32buf(3072, 1.0);
    let k = f32buf(1024, 1.0);
    let v = f32buf(1024, 1.0);
    let r = f32buf(24 * 16, 1.0);
    let sinks = f32buf(24, 1.0);
    let gate = f32buf(3072, 1.0);
    let outs = [f32buf(3072, 0.0), f32buf(3072, 0.0)];
    let heads = [
        f32buf(3072, 0.0),
        f32buf(1024, 0.0),
        f32buf(1024, 0.0),
        f32buf(24 * 16, 0.0),
    ];
    let mut st2 = 0x1234567u64;
    let mut u16buf = |n: usize, scale: f32| {
        let v: Vec<u16> = (0..n).map(|_| bf16_bits(rng(&mut st2) * scale)).collect();
        let b = gpu.alloc::<u16>(n).unwrap();
        b.write(&v).unwrap();
        b
    };
    let q_scale = u16buf(3072, 0.5);
    let rel_scale = u16buf(24 * 16, 0.5);
    let proj = u16buf(16 * rel_extent, 0.5);
    let keys = u16buf(rows * 1024, 1.0);
    let values = u16buf(rows * 1024, 1.0);
    let scale = (128f64).powf(-0.5) as f32;
    let visible = if window > 0 {
        rows.min(window as usize)
    } else {
        rows
    };
    let first_row = (rows - visible) as u32;
    let params = [
        rows as u32 - 1,
        u32::from(window == 0),
        4096,
        0.25f32.to_bits(),
        8.0f32.to_bits(),
        4.0f32.to_bits(),
        1e-6f32.to_bits(),
        first_row,
        visible as u32,
        window,
        if window > 0 {
            window
        } else {
            rel_extent as u32
        },
        scale.to_bits(),
        rows as u32 - 1,
    ];
    let mut reference: Option<Vec<f32>> = None;
    for item in spec.split(',') {
        let f: Vec<&str> = item.split(':').collect();
        let (name, groups, threads): (&str, usize, usize) =
            (f[0], f[1].parse().unwrap(), f[2].parse().unwrap());
        let split = name == "attention_core_split";
        let kernel = lib.kernel(name, if split { 16 } else { 17 }).unwrap();
        let merge = split.then(|| lib.kernel("attention_merge", 4).unwrap());
        let partials = gpu.alloc::<f32>(24 * 16 * 130).unwrap();
        let mut params = params.to_vec();
        if split {
            params.push((groups / 24) as u32);
        }
        let out = &outs[0];
        let visits = 16usize;
        let mut best = f64::MAX;
        for _ in 0..25 {
            let mut pass = gpu.pass().unwrap();
            for _ in 0..visits {
                let mut buffers = vec![
                    q.at(0),
                    k.at(0),
                    v.at(0),
                    r.at(0),
                    sinks.at(0),
                    gate.at(0),
                    q_scale.at(0),
                    rel_scale.at(0),
                    proj.at(0),
                    keys.at(0),
                    values.at(0),
                    heads[0].at(0),
                    heads[1].at(0),
                    heads[2].at(0),
                    heads[3].at(0),
                ];
                if split {
                    buffers.push(partials.at(0));
                } else {
                    buffers.push(out.at(0));
                    buffers.push(outs[1].at(0));
                }
                pass.dispatch(&kernel, &buffers, &params, [groups, 1, 1], [threads, 1, 1])
                    .unwrap();
                if let Some(merge) = &merge {
                    pass.dispatch(
                        merge,
                        &[partials.at(0), gate.at(0), out.at(0), outs[1].at(0)],
                        &params,
                        [24, 1, 1],
                        [128, 1, 1],
                    )
                    .unwrap();
                }
            }
            best = best.min(pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / visits as f64);
        }
        let result = outs[1].read::<f32>();
        let (diff, equal) = match &reference {
            None => (0.0, result.len()),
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
        let bytes = visible as f64 * 8.0 * 512.0 * 3.0;
        println!(
            "rows {rows} window {window} {name:28} {best:8.1} us  ({:.0} GB/s counting the 3x repeat)  rel-rms vs first {diff:.2e}  bit-equal {:.2}%",
            bytes / best / 1e3,
            100.0 * equal as f64 / result.len() as f64
        );
        if reference.is_none() {
            reference = Some(result);
        }
    }
}
