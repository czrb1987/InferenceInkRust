#![allow(clippy::too_many_arguments)]
//! Projection-kernel probe (ignored): timing of matvec variants on the shape of the fused attention
//! projections (8600 rows x 2304) and o_proj (2304 x 3072). cargo test --release --test probe_proj -- --ignored --nocapture
use inkling::gpu::{Gpu, Pass};

const AFFINE: &str = include_str!("../shaders/affine.metal");
const VARIANTS: &str = r#"
inline float4 round_bf16_4(float4 v) { return float4(round_bf16(v.x), round_bf16(v.y), round_bf16(v.z), round_bf16(v.w)); }

// x resident in registers (K = 2304 = 9 steps of 256), R rows per simd group, loads of a row issued together.
template <uint R>
kernel void proj_xres(device const uint* w [[buffer(0)]],
                      device const ushort* scales [[buffer(1)]],
                      device const ushort* biases [[buffer(2)]],
                      device const float* x [[buffer(3)]],
                      device float* y [[buffer(4)]],
                      constant AffineParams& p [[buffer(5)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint STEPS = 9;
    const uint row0 = (group * 4 + simdgroup) * R;
    if (row0 >= p.n) return;
    float xv[STEPS][8];
    float xsum[STEPS];
    for (uint i = 0; i < STEPS; ++i) {
        float s = 0.0f;
        for (uint j = 0; j < 8; j += 4) {
            for (uint q = 0; q < 4; ++q) xv[i][j + q] = x[i * 256 + lane * 8 + j + q];
            s += xv[i][j] + xv[i][j + 1] + xv[i][j + 2] + xv[i][j + 3];
        }
        xsum[i] = s;
    }
    for (uint r = 0; r < R; ++r) {
        const uint row = min(row0 + r, p.n - 1);
        uint pk[STEPS]; float sc[STEPS], bs[STEPS];
        for (uint i = 0; i < STEPS; ++i) {
            pk[i] = w[row * 288 + lane + 32 * i];
            sc[i] = from_bf16_bits(scales[row * 36 + i * 4 + lane / 8]);
            bs[i] = from_bf16_bits(biases[row * 36 + i * 4 + lane / 8]);
        }
        float acc = 0.0f;
        for (uint i = 0; i < STEPS; ++i) {
            float dot = 0.0f;
            for (uint v = 0; v < 8; v += 4) {
                dot += (xv[i][v] * float((pk[i] >> (4 * v)) & 0xFu)
                        + xv[i][v + 1] * float((pk[i] >> (4 * v + 4)) & 0xFu)
                        + xv[i][v + 2] * float((pk[i] >> (4 * v + 8)) & 0xFu)
                        + xv[i][v + 3] * float((pk[i] >> (4 * v + 12)) & 0xFu));
            }
            acc += sc[i] * dot + xsum[i] * bs[i];
        }
        const float t = simd_sum(acc);
        if (lane == 0 && row0 + r < p.n) y[row0 + r] = round_bf16(t);
    }
}
template [[host_name("proj_xres1")]] kernel decltype(proj_xres<1>) proj_xres<1>;
template [[host_name("proj_xres2")]] kernel decltype(proj_xres<2>) proj_xres<2>;
template [[host_name("proj_xres4")]] kernel decltype(proj_xres<4>) proj_xres<4>;
template [[host_name("proj_xres8")]] kernel decltype(proj_xres<8>) proj_xres<8>;

// Baseline structure, K = 2304 (9 steps), batches of U steps: all loads of a batch first, then the arithmetic in order.
template <uint R, uint U, bool TINY>
kernel void proj_batch(device const uint* w [[buffer(0)]],
                      device const ushort* scales [[buffer(1)]],
                      device const ushort* biases [[buffer(2)]],
                      device const float* x [[buffer(3)]],
                      device float* y [[buffer(4)]],
                      constant AffineParams& p [[buffer(5)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint STEPS = 9;
    const uint row0 = (group * 4 + simdgroup) * R;
    if (row0 >= p.n) return;
    float acc[R] = {};
    #pragma unroll
    for (uint b = 0; b < STEPS; b += U) {
        float4 xa[U], xb[U];
        uint pk[U][R]; ushort sc[U][R], bs[U][R];
        #pragma unroll
        for (uint u = 0; u < U; ++u) {
            const uint col = (b + u) * 256 + lane * 8;
            xa[u] = *reinterpret_cast<device const float4*>(x + col);
            xb[u] = *reinterpret_cast<device const float4*>(x + col + 4);
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                const uint row = TINY ? ((row0 + r) & 15u) : min(row0 + r, p.n - 1);
                pk[u][r] = w[row * 288 + (b + u) * 32 + lane];
                sc[u][r] = scales[row * 36 + (b + u) * 4 + lane / 8];
                bs[u][r] = biases[row * 36 + (b + u) * 4 + lane / 8];
            }
        }
        #pragma unroll
        for (uint u = 0; u < U; ++u) {
            const float xv[8] = {xa[u].x, xa[u].y, xa[u].z, xa[u].w, xb[u].x, xb[u].y, xb[u].z, xb[u].w};
            float xsum = 0.0f;
            xsum += xv[0] + xv[1] + xv[2] + xv[3];
            xsum += xv[4] + xv[5] + xv[6] + xv[7];
            #pragma unroll
            for (uint r = 0; r < R; ++r) {
                float dot = 0.0f;
                #pragma unroll
                for (uint v = 0; v < 8; v += 4) {
                    dot += (xv[v] * float((pk[u][r] >> (4 * v)) & 0xFu)
                            + xv[v + 1] * float((pk[u][r] >> (4 * v + 4)) & 0xFu)
                            + xv[v + 2] * float((pk[u][r] >> (4 * v + 8)) & 0xFu)
                            + xv[v + 3] * float((pk[u][r] >> (4 * v + 12)) & 0xFu));
                }
                acc[r] += from_bf16_bits(sc[u][r]) * dot + xsum * from_bf16_bits(bs[u][r]);
            }
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        const float t = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < p.n) y[row0 + r] = round_bf16(t);
    }
}
template [[host_name("proj_batch_2_1")]] kernel decltype(proj_batch<2, 1, false>) proj_batch<2, 1, false>;
template [[host_name("proj_batch_2_3")]] kernel decltype(proj_batch<2, 3, false>) proj_batch<2, 3, false>;
template [[host_name("proj_batch_2_9")]] kernel decltype(proj_batch<2, 9, false>) proj_batch<2, 9, false>;
template [[host_name("proj_batch_1_9")]] kernel decltype(proj_batch<1, 9, false>) proj_batch<1, 9, false>;
template [[host_name("proj_batch_4_3")]] kernel decltype(proj_batch<4, 3, false>) proj_batch<4, 3, false>;
template [[host_name("proj_tiny_2_1")]] kernel decltype(proj_batch<2, 1, true>) proj_batch<2, 1, true>;
template [[host_name("proj_tiny_2_3")]] kernel decltype(proj_batch<2, 3, true>) proj_batch<2, 3, true>;
template [[host_name("proj_batch_1_3")]] kernel decltype(proj_batch<1, 3, false>) proj_batch<1, 3, false>;

// MLX-style: nibbles masked in place (no shift), x pre-divided by 16^i (exact), so the products are the same numbers.
template <uint R, bool TINY, bool XSYN>
kernel void proj_mask(device const uint* w [[buffer(0)]],
                      device const ushort* scales [[buffer(1)]],
                      device const ushort* biases [[buffer(2)]],
                      device const float* x [[buffer(3)]],
                      device float* y [[buffer(4)]],
                      constant AffineParams& p [[buffer(5)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint STEPS = 9;
    const uint row0 = (group * nsg + simdgroup) * R;
    if (row0 >= p.n) return;
    float acc[R] = {};
    for (uint i = 0; i < STEPS; ++i) {
        const uint col = i * 256 + lane * 8;
        const float4 xa = XSYN ? float4(float(col), float(col + 1), float(col + 2), float(col + 3)) * 0.001f : *reinterpret_cast<device const float4*>(x + col);
        const float4 xb = XSYN ? float4(float(col + 4), float(col + 5), float(col + 6), float(col + 7)) * 0.001f : *reinterpret_cast<device const float4*>(x + col + 4);
        float xsum = 0.0f;
        xsum += xa.x + xa.y + xa.z + xa.w;
        xsum += xb.x + xb.y + xb.z + xb.w;
        const float4 sa = float4(xa.x, xa.y * (1.0f / 16.0f), xa.z * (1.0f / 256.0f), xa.w * (1.0f / 4096.0f));
        const float4 sb = float4(xb.x, xb.y * (1.0f / 16.0f), xb.z * (1.0f / 256.0f), xb.w * (1.0f / 4096.0f));
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const uint row = TINY ? ((row0 + r) & 15u) : min(row0 + r, p.n - 1);
            const uint pk = w[row * 288 + i * 32 + lane];
            const uint g = row * 36 + i * 4 + lane / 8;
            // low 16 bits: nibbles 0..3; high 16 bits: nibbles 4..7 (x pre-divided by 16^k within the half word)
            const float lo = sa.x * float(pk & 0x000Fu) + sa.y * float(pk & 0x00F0u) + sa.z * float(pk & 0x0F00u) + sa.w * float(pk & 0xF000u);
            const float hi = sb.x * float(pk & 0x000F0000u) * (1.0f / 65536.0f) + sb.y * float(pk & 0x00F00000u) * (1.0f / 65536.0f)
                           + sb.z * float(pk & 0x0F000000u) * (1.0f / 65536.0f) + sb.w * float(pk & 0xF0000000u) * (1.0f / 65536.0f);
            acc[r] += from_bf16_bits(scales[g]) * (lo + hi) + xsum * from_bf16_bits(biases[g]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        const float t = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < p.n) y[row0 + r] = round_bf16(t);
    }
}
template [[host_name("proj_mask_2")]] kernel decltype(proj_mask<2, false, false>) proj_mask<2, false, false>;
template [[host_name("proj_mask_tiny_2")]] kernel decltype(proj_mask<2, true, false>) proj_mask<2, true, false>;
template [[host_name("proj_mask_xsyn_2")]] kernel decltype(proj_mask<2, false, true>) proj_mask<2, false, true>;
template [[host_name("proj_mask_xsyn_4")]] kernel decltype(proj_mask<4, false, true>) proj_mask<4, false, true>;
template [[host_name("proj_mask_xsyn_tiny_2")]] kernel decltype(proj_mask<2, true, true>) proj_mask<2, true, true>;
template [[host_name("proj_mask_4")]] kernel decltype(proj_mask<4, false, false>) proj_mask<4, false, false>;
template [[host_name("proj_mask_8")]] kernel decltype(proj_mask<8, false, false>) proj_mask<8, false, false>;

// Instruction-mix probe: compute only (tiny weight region, synthetic x). MODE 0: baseline conversion, 1: magic-number
// conversion, 2: no conversion (reinterpret bits), 3: baseline conversion with fma accumulation, 4: nothing but loads + sum.
template <uint MODE>
kernel void proj_mix(device const uint* w [[buffer(0)]],
                      device const ushort* scales [[buffer(1)]],
                      device const ushort* biases [[buffer(2)]],
                      device const float* x [[buffer(3)]],
                      device float* y [[buffer(4)]],
                      constant AffineParams& p [[buffer(5)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint STEPS = 9, R = 2;
    const uint row0 = (group * nsg + simdgroup) * R;
    if (row0 >= p.n) return;
    float acc[R] = {};
    for (uint i = 0; i < STEPS; ++i) {
        const uint col = i * 256 + lane * 8;
        float xv[8];
        for (uint j = 0; j < 8; ++j) xv[j] = float(col + j) * 0.001f;
        float xsum = 0.0f;
        xsum += xv[0] + xv[1] + xv[2] + xv[3];
        xsum += xv[4] + xv[5] + xv[6] + xv[7];
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const uint row = (row0 + r) & 15u;
            const uint pk = w[row * 288 + i * 32 + lane];
            const uint g = row * 36 + i * 4 + lane / 8;
            float dot = 0.0f;
            if (MODE == 4 || MODE == 5) dot = float(pk);
            else if (MODE == 6) dot = float(row);
            #pragma unroll
            for (uint v = 0; v < 8; v += 4) {
                if (MODE >= 4) break;
                float q[4];
                #pragma unroll
                for (uint k = 0; k < 4; ++k) {
                    const uint nib = (pk >> (4 * (v + k))) & 0xFu;
                    if (MODE == 1) q[k] = as_type<float>(nib | 0x4B000000u) - 8388608.0f;
                    else if (MODE == 2) q[k] = as_type<float>(nib | 0x3F800000u);
                    else q[k] = float(nib);
                }
                if (MODE == 3) dot = fma(xv[v + 3], q[3], fma(xv[v + 2], q[2], fma(xv[v + 1], q[1], fma(xv[v], q[0], dot))));
                else dot += (xv[v] * q[0] + xv[v + 1] * q[1] + xv[v + 2] * q[2] + xv[v + 3] * q[3]);
            }
            if (MODE >= 5) acc[r] += dot * 0.5f + xsum;
            else acc[r] += from_bf16_bits(scales[g]) * dot + xsum * from_bf16_bits(biases[g]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        const float t = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < p.n) y[row0 + r] = round_bf16(t);
    }
}
template [[host_name("proj_mix_4")]] kernel decltype(proj_mix<4>) proj_mix<4>;
template [[host_name("proj_mix_5")]] kernel decltype(proj_mix<5>) proj_mix<5>;
template [[host_name("proj_mix_6")]] kernel decltype(proj_mix<6>) proj_mix<6>;
template [[host_name("proj_mix_0")]] kernel decltype(proj_mix<0>) proj_mix<0>;
template [[host_name("proj_mix_1")]] kernel decltype(proj_mix<1>) proj_mix<1>;
template [[host_name("proj_mix_2")]] kernel decltype(proj_mix<2>) proj_mix<2>;
template [[host_name("proj_mix_3")]] kernel decltype(proj_mix<3>) proj_mix<3>;

// Unembedding with 16-byte weight loads: a lane covers 32 consecutive columns per step (1024 per simd group step),
// R rows per simd group, x kept in registers across the rows.
template <uint R>
kernel void unembed16(device const uint4* w [[buffer(0)]],
                      device const ushort* scales [[buffer(1)]],
                      device const ushort* biases [[buffer(2)]],
                      device const float* x [[buffer(3)]],
                      device float* y [[buffer(4)]],
                      constant AffineParams& p [[buffer(5)]],
                      uint group [[threadgroup_position_in_grid]],
                      uint simdgroup [[simdgroup_index_in_threadgroup]],
                      uint nsg [[simdgroups_per_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = (group * nsg + simdgroup) * R;
    if (row0 >= p.n) return;
    const float cap = as_type<float>(p.cap_bits);
    const uint k = p.k;                // 2304
    const uint vecs = k / 32;          // uint4 per row
    const uint groups = k / 64;
    float acc[R] = {};
    for (uint step = 0; step * 32 * 32 < k; ++step) {
        const uint col = step * 1024 + lane * 32;
        if (col >= k) break;
        float xv[32];
        float xsum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < 8; ++i) {
            const float4 t = round_bf16_4(*reinterpret_cast<device const float4*>(x + col + 4 * i));
            xv[4 * i] = t.x; xv[4 * i + 1] = t.y; xv[4 * i + 2] = t.z; xv[4 * i + 3] = t.w;
            xsum += (t.x + t.y) + (t.z + t.w);
        }
        const uint g = col / 64;
        #pragma unroll
        for (uint r = 0; r < R; ++r) {
            const uint row = min(row0 + r, p.n - 1);
            const uint4 pk = w[row * vecs + col / 32];
            float dot = 0.0f;
            #pragma unroll
            for (uint q = 0; q < 4; ++q) {
                const uint word = pk[q];
                dot += (xv[8 * q] * float(word & 0xFu) + xv[8 * q + 1] * float((word >> 4) & 0xFu)
                        + xv[8 * q + 2] * float((word >> 8) & 0xFu) + xv[8 * q + 3] * float((word >> 12) & 0xFu));
                dot += (xv[8 * q + 4] * float((word >> 16) & 0xFu) + xv[8 * q + 5] * float((word >> 20) & 0xFu)
                        + xv[8 * q + 6] * float((word >> 24) & 0xFu) + xv[8 * q + 7] * float(word >> 28));
            }
            acc[r] += from_bf16_bits(scales[row * groups + g]) * dot + xsum * from_bf16_bits(biases[row * groups + g]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < R; ++r) {
        const float t = simd_sum(acc[r]);
        if (lane == 0 && row0 + r < p.n) y[row0 + r] = metal::tanh(t / cap) * cap;
    }
}
template [[host_name("unembed16_4")]] kernel decltype(unembed16<4>) unembed16<4>;
template [[host_name("unembed16_2")]] kernel decltype(unembed16<2>) unembed16<2>;
template [[host_name("unembed16_8")]] kernel decltype(unembed16<8>) unembed16<8>;
"#;

fn run(
    gpu: &Gpu,
    kernel: &inkling::gpu::Kernel,
    n: usize,
    k: usize,
    rows_per_tg: usize,
    threads: usize,
    label: &str,
) -> Vec<f32> {
    run2(gpu, kernel, n, k, rows_per_tg, threads, label, false)
}

fn run2(
    gpu: &Gpu,
    kernel: &inkling::gpu::Kernel,
    n: usize,
    k: usize,
    rows_per_tg: usize,
    threads: usize,
    label: &str,
    warm: bool,
) -> Vec<f32> {
    let calls = 40usize;
    let wbytes = n * k / 2;
    let sbytes = n * k / 64 * 2;
    let w = gpu.alloc::<u8>(wbytes * calls).unwrap();
    let s = gpu.alloc::<u8>(sbytes * calls).unwrap();
    let b = gpu.alloc::<u8>(sbytes * calls).unwrap();
    // deterministic pseudo-random contents
    let mut seed = 12345u32;
    let mut fill = |len: usize, small: bool| -> Vec<u8> {
        (0..len)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                let v = (seed >> 24) as u8;
                if small && i % 2 == 1 {
                    0x3c
                } else {
                    v
                }
            })
            .collect()
    };
    w.write(&fill(wbytes * calls, false)).unwrap();
    s.write(&fill(sbytes * calls, true)).unwrap();
    b.write(&fill(sbytes * calls, true)).unwrap();
    let xs: Vec<f32> = (0..k)
        .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
        .collect();
    let x = gpu.alloc::<f32>(k).unwrap();
    x.write(&xs).unwrap();
    let y = gpu.alloc::<f32>(n).unwrap();
    let tgs = n.div_ceil(rows_per_tg);
    let mut best = f64::MAX;
    for _ in 0..5 {
        let mut pass: Pass = gpu.pass().unwrap();
        for c in 0..calls {
            let c = if warm { 0 } else { c };
            pass.dispatch(
                kernel,
                &[
                    w.at(c * wbytes),
                    s.at(c * sbytes),
                    b.at(c * sbytes),
                    x.at(0),
                    y.at(0),
                ],
                &[n as u32, k as u32, 0u32],
                [tgs, 1, 1],
                [threads, 1, 1],
            )
            .unwrap();
        }
        best = best.min(pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / calls as f64);
    }
    let out = y.read::<f32>();
    let bytes = (wbytes + 2 * sbytes) as f64;
    println!(
        "{label:<28} n={n} k={k}: {best:6.1} us/call  {:6.1} GB/s",
        bytes / best / 1e3
    );
    out
}

#[test]
#[ignore = "measurement probe: projection kernel variants, needs the GPU to itself"]
fn projection_variants() {
    let gpu = Gpu::new().unwrap();
    let lib = gpu.library(&format!("{AFFINE}\n{VARIANTS}")).unwrap();
    for &(n, k) in &[(8600usize, 2304usize), (2304, 3072)] {
        let base = if k == 2304 {
            lib.kernel("affine_matvec_bf16", 5).unwrap()
        } else {
            lib.kernel("affine_matvec_bf16_fast", 5).unwrap()
        };
        let reference = run(&gpu, &base, n, k, 8, 128, "baseline 4sg x 2 rows");
        run2(
            &gpu,
            &base,
            n,
            k,
            8,
            128,
            "baseline warm (same weights)",
            true,
        );
        if k != 2304 {
            continue;
        }
        for threads in [64usize, 128, 256, 512, 1024] {
            let nsg = threads / 32;
            let kern = lib.kernel("proj_mask_2", 5).unwrap();
            run(
                &gpu,
                &kern,
                n,
                k,
                2 * nsg,
                threads,
                &format!("proj_mask_2 threads={threads}"),
            );
            let kern = lib.kernel("proj_mix_2", 5).unwrap();
            run(
                &gpu,
                &kern,
                n,
                k,
                2 * nsg,
                threads,
                &format!("proj_mix_2 compute-only threads={threads}"),
            );
        }
        for (name, r) in [
            ("proj_mix_0", 2usize),
            ("proj_mix_4", 2),
            ("proj_mix_5", 2),
            ("proj_mix_6", 2),
            ("proj_mix_1", 2),
            ("proj_mix_2", 2),
            ("proj_mix_3", 2),
            ("proj_mask_2", 2),
            ("proj_mask_xsyn_2", 2),
            ("proj_mask_xsyn_4", 4),
            ("proj_mask_xsyn_tiny_2", 2),
            ("proj_mask_4", 4),
            ("proj_mask_8", 8),
            ("proj_tiny_2_1", 2),
            ("proj_tiny_2_3", 2),
            ("proj_batch_2_1", 2),
            ("proj_batch_2_3", 2),
            ("proj_batch_2_9", 2),
            ("proj_batch_1_9", 1),
            ("proj_batch_1_3", 1),
            ("proj_batch_4_3", 4),
        ] {
            let kern = lib.kernel(name, 5).unwrap();
            let out = run(&gpu, &kern, n, k, 4 * r, 128, name);
            let diff = out
                .iter()
                .zip(&reference)
                .filter(|(a, b)| a.to_bits() != b.to_bits())
                .count();
            println!("   differing elements vs baseline: {diff}");
        }
    }
}

/// Unembedding shape (200058 x 2304): rows per simd group and simd groups per threadgroup.
#[test]
#[ignore = "measurement probe: unembedding layouts, needs the GPU to itself"]
fn unembedding_variants() {
    let gpu = Gpu::new().unwrap();
    for (r, nsg) in [(8usize, 2usize), (8, 4), (16, 2), (16, 1), (12, 2), (32, 1)] {
        let src = AFFINE
            .replace(
                "UNEMBED_ROWS_PER_SIMDGROUP = 4",
                &format!("UNEMBED_ROWS_PER_SIMDGROUP = {r}"),
            )
            .replace(
                "UNEMBED_ROWS_PER_GROUP = 2 * UNEMBED_ROWS_PER_SIMDGROUP",
                &format!("UNEMBED_ROWS_PER_GROUP = {nsg} * UNEMBED_ROWS_PER_SIMDGROUP"),
            );
        let lib = gpu.library(&src).unwrap();
        let kern = lib.kernel("affine_matvec_softcap", 5).unwrap();
        // calls=1 region: the softcap kernel reads the whole matrix once per call; chain of 4 distinct copies is too big, so reuse
        let n = 200058usize;
        let k = 2304usize;
        let wbytes = n * k / 2;
        let sbytes = n * k / 64 * 2;
        let w = gpu.alloc::<u8>(wbytes).unwrap();
        let sc = gpu.alloc::<u8>(sbytes).unwrap();
        let b = gpu.alloc::<u8>(sbytes).unwrap();
        w.write(&vec![0x37u8; wbytes]).unwrap();
        sc.write(&vec![0x3cu8; sbytes]).unwrap();
        b.write(&vec![0x3cu8; sbytes]).unwrap();
        let x = gpu.alloc::<f32>(k).unwrap();
        x.write(&(0..k).map(|i| (i % 7) as f32 * 0.1).collect::<Vec<_>>())
            .unwrap();
        let y = gpu.alloc::<f32>(n).unwrap();
        let tgs = n.div_ceil(r * nsg);
        let mut best = f64::MAX;
        for _ in 0..6 {
            let mut pass: Pass = gpu.pass().unwrap();
            for _ in 0..8 {
                pass.dispatch(
                    &kern,
                    &[w.at(0), sc.at(0), b.at(0), x.at(0), y.at(0)],
                    &[n as u32, k as u32, 0x41f00000u32],
                    [tgs, 1, 1],
                    [32 * nsg, 1, 1],
                )
                .unwrap();
            }
            best = best.min(pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / 8.0);
        }
        println!(
            "unembedding rows/sg={r} sg/tg={nsg}: {best:.0} us  ({:.0} GB/s)",
            (wbytes + 2 * sbytes) as f64 / best / 1e3
        );
    }
}

#[test]
#[ignore = "measurement probe: unembedding wide loads, needs the GPU to itself"]
fn unembedding_wide_loads() {
    let gpu = Gpu::new().unwrap();
    let lib = gpu.library(&format!("{AFFINE}\n{VARIANTS}")).unwrap();
    let n = 200058usize;
    let k = 2304usize;
    let wbytes = n * k / 2;
    let sbytes = n * k / 64 * 2;
    let w = gpu.alloc::<u8>(wbytes).unwrap();
    let sc = gpu.alloc::<u8>(sbytes).unwrap();
    let b = gpu.alloc::<u8>(sbytes).unwrap();
    let mut seed = 99u32;
    let wv: Vec<u8> = (0..wbytes)
        .map(|_| {
            seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
            (seed >> 24) as u8
        })
        .collect();
    w.write(&wv).unwrap();
    sc.write(
        &(0..sbytes)
            .map(|i| if i % 2 == 1 { 0x3c } else { (i * 7) as u8 })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    b.write(
        &(0..sbytes)
            .map(|i| if i % 2 == 1 { 0xbc } else { (i * 13) as u8 })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let x = gpu.alloc::<f32>(k).unwrap();
    x.write(
        &(0..k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let y = gpu.alloc::<f32>(n).unwrap();
    let run = |name: &str, r: usize, nsg: usize| -> Vec<f32> {
        let kern = lib.kernel(name, 5).unwrap();
        let tgs = n.div_ceil(r * nsg);
        let mut best = f64::MAX;
        for _ in 0..6 {
            let mut pass: Pass = gpu.pass().unwrap();
            for _ in 0..8 {
                pass.dispatch(
                    &kern,
                    &[w.at(0), sc.at(0), b.at(0), x.at(0), y.at(0)],
                    &[n as u32, k as u32, 0x41f00000u32],
                    [tgs, 1, 1],
                    [32 * nsg, 1, 1],
                )
                .unwrap();
            }
            best = best.min(pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / 8.0);
        }
        println!(
            "{name} rows/sg={r} sg/tg={nsg}: {best:.0} us  ({:.0} GB/s)",
            (wbytes + 2 * sbytes) as f64 / best / 1e3
        );
        y.read::<f32>()
    };
    // reference: the engine's softcap kernel (4 rows x 2 simd groups)
    let reference = {
        let kern = lib.kernel("affine_matvec_softcap", 5).unwrap();
        let tgs = n.div_ceil(8);
        let mut pass: Pass = gpu.pass().unwrap();
        pass.dispatch(
            &kern,
            &[w.at(0), sc.at(0), b.at(0), x.at(0), y.at(0)],
            &[n as u32, k as u32, 0x41f00000u32],
            [tgs, 1, 1],
            [64, 1, 1],
        )
        .unwrap();
        pass.finish().unwrap();
        y.read::<f32>()
    };
    for (name, r, nsg) in [
        ("unembed16_4", 4usize, 2usize),
        ("unembed16_2", 2, 2),
        ("unembed16_8", 8, 2),
        ("unembed16_4", 4, 4),
    ] {
        let out = run(name, r, nsg);
        let worst = out
            .iter()
            .zip(&reference)
            .map(|(a, b)| (a - b).abs())
            .fold(0.0f32, f32::max);
        let top = |v: &[f32]| {
            v.iter()
                .enumerate()
                .max_by(|a, b| a.1.total_cmp(b.1))
                .unwrap()
                .0
        };
        println!(
            "   max |diff| vs engine kernel {worst:.2e}; argmax {} vs {}",
            top(&out),
            top(&reference)
        );
    }
}

/// The engine's table-driven fused projection kernel on the shape of an attention layer (six segments), against the
/// plain matvec on the same bytes.
#[test]
#[ignore = "measurement probe: fused multi kernel against plain matvec, needs the GPU to itself"]
fn multi_kernel_prologue() {
    for segs in [vec![3072usize, 1024, 1024, 384, 3072, 24], vec![8600usize]] {
        multi_kernel_run(&segs);
    }
}

fn multi_kernel_run(segs: &[usize]) {
    let gpu = Gpu::new().unwrap();
    let sources = [
        ("engine kernel", AFFINE.to_owned()),
        ("unrolled segment search", AFFINE.replace(
            "    uint seg = 0;\n    for (uint i = 1; i < count; ++i) {\n        if (group >= table[2 + i * MULTI_SEGMENT_WORDS + 2]) seg = i;\n    }",
            "    uint seg = 0;\n    #pragma unroll\n    for (uint i = 1; i < 8; ++i) {\n        if (i < count && group >= table[2 + i * MULTI_SEGMENT_WORDS + 2]) seg = i;\n    }")),
        ("no shard pick", AFFINE.replace("device const uchar* shard = t[0] == 0 ? shard0 : t[0] == 1 ? shard1 : t[0] == 2 ? shard2 : shard3;", "device const uchar* shard = shard0;")),
        ("no conv epilogue", AFFINE.replace("            if (kind != 0) {", "            if (false) {")),
    ];
    for (label, source) in &sources {
        println!("-- {label}");
        multi_kernel_with(&gpu, source, segs);
    }
}

fn multi_kernel_with(gpu: &Gpu, source: &str, segs: &[usize]) {
    let lib = gpu.library(source).unwrap();
    let multi = lib.kernel("affine_multi_bf16", 10).unwrap();
    let plain = lib.kernel("affine_matvec_bf16", 5).unwrap();
    let k = 2304usize;
    let n: usize = segs.iter().sum();
    let calls = 40usize;
    let wbytes = n * k / 2;
    let sbytes = n * k / 64 * 2;
    // one buffer holding [weights | scales | biases] of 40 calls' worth; all four "shards" alias it
    let per_call = wbytes + 2 * sbytes;
    let big = gpu.alloc::<u8>(per_call * calls).unwrap();
    let mut seed = 5u32;
    big.write(
        &(0..per_call * calls)
            .map(|i| {
                seed = seed.wrapping_mul(1664525).wrapping_add(1013904223);
                if i % 2 == 1 {
                    0x3c
                } else {
                    (seed >> 24) as u8
                }
            })
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let x = gpu.alloc::<f32>(k * 3).unwrap();
    x.write(
        &(0..3 * k)
            .map(|i| ((i * 37 % 101) as f32 - 50.0) / 50.0)
            .collect::<Vec<_>>(),
    )
    .unwrap();
    let y = gpu.alloc::<f32>(n + 64).unwrap();
    let dummy = gpu.alloc::<f32>(1 << 16).unwrap();
    let mut best = f64::MAX;
    for _ in 0..5 {
        let mut pass: Pass = gpu.pass().unwrap();
        for c in 0..calls {
            let base = c * per_call;
            let mut table: Vec<u32> = vec![segs.len() as u32, k as u32];
            let (mut first_tg, mut row_off) = (0usize, 0usize);
            for &rows in segs {
                let w_off = base + row_off * k / 2;
                let s_off = base + wbytes + row_off * k / 64 * 2;
                let b_off = base + wbytes + sbytes + row_off * k / 64 * 2;
                table.extend([
                    0,
                    rows as u32,
                    first_tg as u32,
                    0,
                    row_off as u32,
                    w_off as u32,
                    0,
                    s_off as u32,
                    0,
                    b_off as u32,
                    0,
                    0,
                    0,
                    0,
                    0,
                ]);
                first_tg += rows.div_ceil(8);
                row_off += rows;
            }
            let tgs = first_tg;
            pass.dispatch(
                &multi,
                &[
                    big.at(0),
                    big.at(0),
                    big.at(0),
                    big.at(0),
                    x.at(0),
                    y.at(0),
                    dummy.at(0),
                    dummy.at(0),
                    dummy.at(0),
                    dummy.at(0),
                ],
                &table,
                [tgs, 1, 1],
                [128, 1, 1],
            )
            .unwrap();
        }
        best = best.min(pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / calls as f64);
    }
    println!(
        "multi kernel (table, {} segments, {n} rows): {best:.1} us/call",
        segs.len()
    );
    let mut best = f64::MAX;
    for _ in 0..5 {
        let mut pass: Pass = gpu.pass().unwrap();
        for c in 0..calls {
            let base = c * per_call;
            pass.dispatch(
                &plain,
                &[
                    big.at(base),
                    big.at(base + wbytes),
                    big.at(base + wbytes + sbytes),
                    x.at(0),
                    y.at(0),
                ],
                &[n as u32, k as u32, 0u32],
                [n.div_ceil(8), 1, 1],
                [128, 1, 1],
            )
            .unwrap();
        }
        best = best.min(pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / calls as f64);
    }
    println!("plain matvec, same bytes ({n} rows): {best:.1} us/call");
}
