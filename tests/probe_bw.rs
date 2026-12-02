//! Bandwidth probe (ignored by default): what does a pure streaming read cost as a function of its size
//! and shape? Run: cargo test --release --test probe_bw -- --ignored --nocapture
use inkling::gpu::{Gpu, Pass};

const SRC: &str = r#"
kernel void read_stream(device const uint4* data [[buffer(0)]],
                        device uint* sink [[buffer(1)]],
                        constant uint& n_vec [[buffer(2)]],      // uint4 per threadgroup region
                        uint tg [[threadgroup_position_in_grid]],
                        uint tid [[thread_index_in_threadgroup]]) {
    device const uint4* p = data + ulong(tg) * n_vec;
    uint4 acc = 0;
    for (uint i = tid; i < n_vec; i += 256 * 4) {
        uint4 a = p[i];
        uint4 b = (i + 256 < n_vec) ? p[i + 256] : 0;
        uint4 c = (i + 512 < n_vec) ? p[i + 512] : 0;
        uint4 d = (i + 768 < n_vec) ? p[i + 768] : 0;
        acc ^= a ^ b ^ c ^ d;
    }
    uint r = acc.x ^ acc.y ^ acc.z ^ acc.w;
    if (r == 0x12345678u) sink[tg] = r;
}
"#;

#[test]
#[ignore = "measurement probe: streaming cost by size, needs the GPU to itself"]
fn stream_cost_by_size() {
    let gpu = Gpu::new().unwrap();
    let lib = gpu.library(SRC).unwrap();
    let kernel = lib.kernel("read_stream", 2).unwrap();
    let total_mb = 512usize;
    let data = gpu.alloc::<u32>(total_mb << 18).unwrap();
    let sink = gpu.alloc::<u32>(1 << 16).unwrap();
    for &(mb_x10, tgs) in &[
        (40usize, 256usize),
        (40, 1000),
        (75, 256),
        (75, 1000),
        (240, 512),
        (240, 2000),
        (1200, 2000),
    ] {
        let bytes = mb_x10 * 100_000;
        let per_tg_vec = (bytes / 16 / tgs) as u32;
        let calls = (total_mb * (1 << 20) / bytes).min(48);
        let mut best = f64::MAX;
        for _ in 0..4 {
            let mut pass: Pass = gpu.pass().unwrap();
            for c in 0..calls {
                let off = (c * bytes) & !15;
                pass.dispatch(
                    &kernel,
                    &[data.at(off), sink.at(0)],
                    &[per_tg_vec],
                    [tgs, 1, 1],
                    [256, 1, 1],
                )
                .unwrap();
            }
            let t = pass.finish().unwrap();
            best = best.min(t.gpu.as_secs_f64() * 1e6 / calls as f64);
        }
        println!(
            "{:>6.1} MB in {:>5} TGs: {:>7.1} us/call = {:>6.1} GB/s",
            bytes as f64 / 1e6,
            tgs,
            best,
            bytes as f64 / best / 1e3
        );
    }
}

const GLUE: &str = r#"
kernel void trivial(device float* a [[buffer(0)]], uint t [[thread_position_in_grid]]) { a[t] = a[t] + 1.0f; }
kernel void trivial_big(device float* a [[buffer(0)]], uint t [[thread_position_in_grid]]) { a[t] = a[t] * 1.0001f + 1.0f; }
"#;

/// Cost of one serial dispatch of a trivial kernel, by grid size (chain of 600 in one command buffer).
#[test]
#[ignore = "measurement probe: cost of a trivial dispatch, needs the GPU to itself"]
fn dispatch_floor() {
    let gpu = Gpu::new().unwrap();
    let lib = gpu.library(GLUE).unwrap();
    let kernel = lib.kernel("trivial", 1).unwrap();
    let a = gpu.alloc::<f32>(1 << 20).unwrap();
    for &(tgs, threads) in &[
        (1usize, 32usize),
        (1, 1024),
        (8, 256),
        (64, 256),
        (256, 256),
        (1024, 256),
    ] {
        let mut best = f64::MAX;
        for _ in 0..5 {
            let mut pass: Pass = gpu.pass().unwrap();
            for _ in 0..600 {
                pass.dispatch::<u32>(&kernel, &[a.at(0)], &[], [tgs, 1, 1], [threads, 1, 1])
                    .unwrap();
            }
            best = best.min(pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / 600.0);
        }
        println!("trivial kernel, {tgs} TGs x {threads} threads: {best:.2} us per dispatch (600 in a chain)");
    }
}

/// Streaming 24 MB regions out of each checkpoint shard buffer (zero-copy file mapping or aligned copy) and out of a
/// plain allocated buffer.
#[test]
#[ignore = "measurement probe: streaming out of the shard buffers, needs the GPU to itself"]
fn stream_by_shard() {
    use inkling::gpu::Weights;
    use inkling::weights::Checkpoint;
    use std::sync::Arc;
    let gpu = Gpu::new().unwrap();
    let ckpt = Arc::new(Checkpoint::open(&inkling::default_model_dir()).unwrap());
    let weights = Weights::new(&gpu, &ckpt).unwrap();
    for load in weights.load_all().unwrap() {
        println!(
            "shard {}: pad {} copied {} MB in {:?}",
            load.shard,
            load.pad,
            load.copied_bytes >> 20,
            load.elapsed
        );
    }
    let lib = gpu.library(SRC).unwrap();
    let kernel = lib.kernel("read_stream", 2).unwrap();
    let sink = gpu.alloc::<u32>(1 << 16).unwrap();
    let bytes = 24_000_000usize;
    let tgs = 1000usize;
    let per_tg_vec = (bytes / 16 / tgs) as u32;
    for shard in 0..weights.shard_count() {
        let base = weights.shard_binding(shard).unwrap();
        // 160 regions of 24 MB from 256 MB on, wrapped inside the shard: the smallest shard
        // (1.25 GB) is shorter than 160 regions laid end to end.
        let span = base.buffer().len() - (1 << 28) - bytes;
        let mut best = f64::MAX;
        for round in 0..4 {
            let mut pass: Pass = gpu.pass().unwrap();
            for c in 0..40usize {
                let off = (((round * 40 + c) * bytes) % span + (1 << 28)) & !15;
                pass.dispatch(
                    &kernel,
                    &[base.buffer().at(off), sink.at(0)],
                    &[per_tg_vec],
                    [tgs, 1, 1],
                    [256, 1, 1],
                )
                .unwrap();
            }
            best = best.min(pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / 40.0);
        }
        println!(
            "shard {shard}: {best:.1} us per 24 MB = {:.1} GB/s",
            bytes as f64 / best / 1e3
        );
    }
}
