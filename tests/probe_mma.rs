//! What does the 8x8x8 simdgroup matrix unit deliver on this GPU (ignored by default)?
//! Run: cargo test --release --test probe_mma -- --ignored --nocapture
use inkling::gpu::{Gpu, Pass};

const SRC: &str = r#"
// 16 independent accumulators, operands in registers: the matrix unit alone.
kernel void mma_regs(device float* sink [[buffer(0)]], constant uint& iters [[buffer(1)]],
                     uint tid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup half tile[64 * 8];
    for (uint i = tid; i < 64 * 8; i += 128) tile[i] = half(0.001f * float(i % 7));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_half8x8 a[4], b[4];
    for (uint i = 0; i < 4; ++i) { simdgroup_load(a[i], tile + i * 64, 8); simdgroup_load(b[i], tile + 256 + i * 64, 8); }
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint it = 0; it < iters; ++it)
        for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    float s = 0.0f;
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) s += acc[i][j].thread_elements()[0];
    if (s == 123456.0f) sink[tg] = s;
}

// The same with the 8 operand fragments loaded from threadgroup memory in every iteration (as the GEMM kernels do).
kernel void mma_loads(device float* sink [[buffer(0)]], constant uint& iters [[buffer(1)]],
                      uint tid [[thread_index_in_threadgroup]], uint tg [[threadgroup_position_in_grid]]) {
    threadgroup half tile[64 * 40];
    for (uint i = tid; i < 64 * 40; i += 128) tile[i] = half(0.001f * float(i % 7));
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint it = 0; it < iters; ++it) {
        const uint kk = it % 4;
        simdgroup_half8x8 a[4], b[4];
        for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], tile + i * 8 * 40 + kk * 8, 40);
        for (uint j = 0; j < 4; ++j) simdgroup_load(b[j], tile + (32 + j * 8) * 40 + kk * 8, 40, ulong2(0, 0), true);
        for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    float s = 0.0f;
    for (uint i = 0; i < 4; ++i) for (uint j = 0; j < 4; ++j) s += acc[i][j].thread_elements()[0];
    if (s == 123456.0f) sink[tg] = s;
}
"#;

#[test]
#[ignore = "measurement probe: matrix-unit rate, needs the GPU to itself"]
fn matrix_unit_rate() {
    let gpu = Gpu::new().unwrap();
    let lib = gpu.library(SRC).unwrap();
    let sink = gpu.alloc::<f32>(1 << 16).unwrap();
    for name in ["mma_regs", "mma_loads"] {
        let kernel = lib.kernel(name, 1).unwrap();
        let (tgs, iters) = (2048usize, 2048u32);
        let mut best = f64::MAX;
        for _ in 0..4 {
            let mut pass: Pass = gpu.pass().unwrap();
            pass.dispatch(&kernel, &[sink.at(0)], &[iters], [tgs, 1, 1], [128, 1, 1])
                .unwrap();
            best = best.min(pass.finish().unwrap().gpu.as_secs_f64());
        }
        let macs = tgs as f64 * 4.0 * iters as f64 * 16.0 * 512.0;
        println!(
            "{name}: {:.2} T MAC/s ({:.1} ms)",
            macs / best / 1e12,
            best * 1e3
        );
    }
}
