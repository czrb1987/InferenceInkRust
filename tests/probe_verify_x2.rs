//! Speculative-verify probe (ignored by default): what the NVFP4 up/gate expert kernel costs when one
//! visit serves two tokens. `nvfp4_up_gate` (one token, 8 routes) is timed against `x2`, a copy that
//! multiplies every decoded weight with two input vectors (an expert both tokens chose: the weight
//! bytes and the table lookups are paid once). Two tokens that share no expert cost 2x the first.
//! Run: cargo test --release --test probe_verify_x2 -- --ignored --nocapture
use inkling::gpu::Gpu;

const HIDDEN: usize = 2304;
const INTER: usize = 1152;
const EXPERTS: usize = 128;

const X2: &str = r#"
inline float2 dot16_fp4_x2(uint2 w, const thread float4* x, const thread float4* y, const threadgroup half2* pair) {
    float2 v0 = float2(pair[w.x & 255u]);
    float2 a = x[0].xy * v0, b = y[0].xy * v0;
    float2 v;
    v = float2(pair[extract_bits(w.x, 8, 8)]);  a = fma(x[0].zw, v, a); b = fma(y[0].zw, v, b);
    v = float2(pair[extract_bits(w.x, 16, 8)]); a = fma(x[1].xy, v, a); b = fma(y[1].xy, v, b);
    v = float2(pair[w.x >> 24]);                a = fma(x[1].zw, v, a); b = fma(y[1].zw, v, b);
    v = float2(pair[w.y & 255u]);               a = fma(x[2].xy, v, a); b = fma(y[2].xy, v, b);
    v = float2(pair[extract_bits(w.y, 8, 8)]);  a = fma(x[2].zw, v, a); b = fma(y[2].zw, v, b);
    v = float2(pair[extract_bits(w.y, 16, 8)]); a = fma(x[3].xy, v, a); b = fma(y[3].xy, v, b);
    v = float2(pair[w.y >> 24]);                a = fma(x[3].zw, v, a); b = fma(y[3].zw, v, b);
    return float2(a.x + a.y, b.x + b.y);
}

kernel void x2(device const uint* up_w [[buffer(0)]], device const uchar* up_s [[buffer(1)]],
               device const float* up_g [[buffer(2)]], device const uint* gate_w [[buffer(3)]],
               device const uchar* gate_s [[buffer(4)]], device const float* gate_g [[buffer(5)]],
               device const float4* x [[buffer(6)]], device const float* score [[buffer(7)]],
               device const float* bias [[buffer(8)]], device int* out_index [[buffer(9)]],
               device float* out_weight [[buffer(10)]], device float* act [[buffer(11)]],
               constant float* caps [[buffer(12)]],
               uint3 tg [[threadgroup_position_in_grid]], uint tid [[thread_index_in_threadgroup]]) {
    constexpr int CH = HIDDEN / 16;
    threadgroup half2 pair[256];
    threadgroup half scale_of[256];
    threadgroup int selected[TOP_K];
    threadgroup float selected_weight[TOP_K];
    fill_nvfp4_tables(pair, scale_of, tid);
    if (tid < 32) select_experts(score, bias, caps[2], selected, selected_weight, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint route = tg.z;
    const int l = int(tid & 15u);
    const int row0 = int(tg.y) * UG_ROWS + int(tid >> 4) * UG_R;
    const int e = selected[route];
    const size_t base = size_t(e) * INTER + row0;
    const device uint* wu = up_w + base * CH * 2;
    const device uint* wg = gate_w + base * CH * 2;
    const device uchar* su = up_s + base * CH;
    const device uchar* sgate = gate_s + base * CH;
    float2 au[UG_R] = {}, ag[UG_R] = {};
    for (int i = 0; i < CH / 16; ++i) {
        const int c = l + 16 * i;
        float4 xv[4], yv[4];
        for (int j = 0; j < 4; ++j) { xv[j] = x[c * 4 + j]; yv[j] = x[HIDDEN / 4 + c * 4 + j]; }
        for (int r = 0; r < UG_R; ++r) {
            au[r] = fma(float(scale_of[su[r * CH + c]]), dot16_fp4_x2(load2(wu + 2 * (r * CH + c)), xv, yv, pair), au[r]);
            ag[r] = fma(float(scale_of[sgate[r * CH + c]]), dot16_fp4_x2(load2(wg + 2 * (r * CH + c)), xv, yv, pair), ag[r]);
        }
    }
    const float fu = up_g[e] * NV_FOLD;
    const float fg = gate_g[e] * NV_FOLD;
    for (int r = 0; r < UG_R; ++r) {
        for (int t = 0; t < 2; ++t) {
            const float u = round_bf16(sum16(au[r][t]) * fu);
            const float g = round_bf16(sum16(ag[r][t]) * fg);
            if (l == 0) act[(t * TOP_K + route) * INTER + row0 + r] = softcapped_swiglu(u, g, caps[0], caps[1]);
        }
    }
}
"#;

fn rng(state: &mut u64) -> u32 {
    *state ^= *state << 13;
    *state ^= *state >> 7;
    *state ^= *state << 17;
    (*state >> 32) as u32
}

#[test]
#[ignore = "measurement probe: needs the GPU to itself"]
fn verify_two_tokens() {
    let gpu = Gpu::new().unwrap();
    let shader = include_str!("../shaders/experts.metal");
    let src = format!(
        "#define HIDDEN {HIDDEN}\n#define INTER {INTER}\n#define EXPERTS {EXPERTS}\n#define TOP_K 8\n\
         #define PF_TM 16u\n{shader}\n{X2}"
    );
    let lib = gpu.library(&src).unwrap();
    let mut st = 0x9e3779b97f4a7c15u64;
    let mut words = |n: usize, f: &mut dyn FnMut(u32) -> u32| {
        let v: Vec<u32> = (0..n).map(|_| f(rng(&mut st))).collect();
        let b = gpu.alloc::<u32>(n).unwrap();
        b.write(&v).unwrap();
        b
    };
    let codes = EXPERTS * INTER * HIDDEN / 8; // u32 words, 8 codes each
    let scales = EXPERTS * INTER * HIDDEN / 16 / 4; // one byte per 16 values
    let up_w = words(codes, &mut |r| r);
    let gate_w = words(codes, &mut |r| r);
    let small_scale = |r: u32| (r & 0x3f3f_3f3f) | 0x3030_3030; // finite E4M3 bytes
    let up_s = words(scales, &mut |r| small_scale(r));
    let gate_s = words(scales, &mut |r| small_scale(r));
    let up_g = words(EXPERTS, &mut |_| 1.0f32.to_bits());
    let gate_g = words(EXPERTS, &mut |_| 1.0f32.to_bits());
    let x = words(2 * HIDDEN, &mut |r| {
        ((r >> 9) as f32 / 8388608.0 - 0.5).to_bits()
    });
    // A different choice of experts at every visit, as in the model: 48 visits x 8 routes read
    // ~1 GB, so the weights come from DRAM, not from the 48 MB system cache.
    let scores: Vec<_> = (0..48)
        .map(|_| words(EXPERTS, &mut |r| ((r >> 9) as f32 / 8388608.0).to_bits()))
        .collect();
    let bias = words(EXPERTS, &mut |_| 0);
    let out_index = gpu.alloc::<u32>(8).unwrap();
    let out_weight = gpu.alloc::<f32>(8).unwrap();
    let act = gpu.alloc::<f32>(2 * 8 * INTER).unwrap();
    let caps = [30.0f32, 30.0, 1.0];
    for name in ["nvfp4_up_gate", "x2", "nvfp4_up_gate", "x2"] {
        let kernel = lib.kernel(name, 12).unwrap();
        let visits = scores.len();
        let mut best = f64::MAX;
        for _ in 0..30 {
            let mut pass = gpu.pass().unwrap();
            for score in &scores {
                let b = [
                    up_w.at(0),
                    up_s.at(0),
                    up_g.at(0),
                    gate_w.at(0),
                    gate_s.at(0),
                    gate_g.at(0),
                    x.at(0),
                    score.at(0),
                    bias.at(0),
                    out_index.at(0),
                    out_weight.at(0),
                    act.at(0),
                ];
                pass.dispatch(&kernel, &b, &caps, [1, INTER / 32, 8], [256, 1, 1])
                    .unwrap();
            }
            best = best.min(pass.finish().unwrap().gpu.as_secs_f64() * 1e6 / visits as f64);
        }
        println!("{name:16} {best:7.1} us per visit");
    }
}
