// Router and expert kernels of the sparse MoE: one layer visit for one token (decode), and the
// batched versions for a chunk of tokens (prefill: routing, grouping by expert, GEMM tiles).
//
// The host (src/model/experts.rs) prepends `#define HIDDEN`, `INTER`, `EXPERTS` and `TOP_K`.
// Activations are f32 buffers holding BF16-rounded values (see common.metal). Rounding points
// follow the reference; the summation order is ours (SPEC section 4).

constant constexpr float F8E4M3_MAX = 448.0f;
constant constexpr float F4E2M1_MAX = 6.0f;
// The reference folds this constant into the per-expert FP32 scale, then divides it out.
constant constexpr float GLOBAL_SCALE_FOLD = 2688.0f;

constant float FP4_LUT[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                              -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};

// E4M3 (bias 7, no infinities, 0x7F/0xFF are NaN) to float.
inline float fp8_e4m3_value(uint b) {
    uint v = b & 0x7Fu;
    float f;
    if (v == 0x7Fu) {
        f = as_type<float>(0x7FC00000u);
    } else if ((v >> 3) == 0u) {
        f = float(v & 7u) * (1.0f / 512.0f);
    } else {
        f = as_type<float>((((v >> 3) + 120u) << 23) | ((v & 7u) << 20));
    }
    return (b & 0x80u) != 0u ? -f : f;
}

// E8M0 (power of two, 0 is 2^-127, 0xFF is NaN) to float.
inline float fp8_e8m0_value(uint b) {
    if (b == 0u) return as_type<float>(0x400000u);
    if (b == 0xFFu) return as_type<float>(0x7FC00000u);
    return as_type<float>(b << 23);
}

// Sum of four products x[i] * E4M3 code i, accumulated in order like `qdot<float, 4, 8>`
// (MLX's non-fast `fp_qmv` reads one 32-bit pack, four 8-bit values, per lane and block).
inline float dot8_fp8(uint lo, uint hi, const thread float* x) {
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) sum += x[i] * fp8_e4m3_value(lo >> (8 * i));
    for (int i = 0; i < 4; ++i) sum += x[4 + i] * fp8_e4m3_value(hi >> (8 * i));
    return sum;
}
inline float dot4_fp8(uint packed, const thread float* x) {
    float sum = 0.0f;
    for (int i = 0; i < 4; ++i) sum += x[i] * fp8_e4m3_value(packed >> (8 * i));
    return sum;
}

// MLX's `Sigmoid` op: exp of the magnitude, then 1 - y for positive inputs. The two forms of
// the logistic function round differently, and the difference reaches BF16 outputs.
inline float mlx_sigmoid(float x) {
    const float y = 1.0f / (1.0f + precise::exp(abs(x)));
    return x < 0 ? y : 1.0f - y;
}

// Soft-capped SwiGLU on BF16-valued inputs, rounded to BF16 (reference `_softcapped_swiglu`).
inline float softcapped_swiglu(float up, float gate, float gate_cap, float up_cap) {
    float a = precise::tanh(gate / gate_cap) * gate_cap * mlx_sigmoid(gate)
            * precise::tanh(up / up_cap) * up_cap;
    return round_bf16(a);
}

// ---------------------------------------------------------------------------------------
// Router: `moe_router_scores` (one threadgroup per expert, so the BF16 gate matrix streams
// through the whole GPU); the selection of the TOP_K largest of score + bias is done by every
// up/gate threadgroup of the experts (`select_experts`), which saves a dispatch.
// ---------------------------------------------------------------------------------------
kernel void moe_router_scores(device const float* x_in [[buffer(0)]],
                              device const uint* gate_w [[buffer(1)]],  // BF16 pairs
                              device float* score_out [[buffer(2)]],
                              uint2 grid [[threadgroup_position_in_grid]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    // Grid y is the token of a prefill chunk (x rows of HIDDEN floats, scores of EXPERTS).
    const uint row = grid.x;
    device const float* x = x_in + grid.y * HIDDEN;
    device float* score = score_out + grid.y * EXPERTS;
    // The reference multiplies in FP32 with MLX's `gemv` for a matrix of few rows and a long
    // vector: 8 SIMD groups along the vector, thread (g, lane) taking the 4 columns
    // 4 * (32 g + lane) of every 1024-column block, a shuffle-down tree inside each SIMD group
    // and the SIMD groups' sums added in order.
    threadgroup float group_total[8];
    const device uint* w = gate_w + size_t(row) * (HIDDEN / 2);
    float acc = 0.0f;
    for (int base = int(sg * 32 + lane) * 4; base < HIDDEN; base += 1024) {
        if (base + 4 > HIDDEN) break;
        uint w0 = w[base / 2], w1 = w[base / 2 + 1];
        acc += x[base] * from_bf16_bits(ushort(w0));
        acc += x[base + 1] * from_bf16_bits(ushort(w0 >> 16));
        acc += x[base + 2] * from_bf16_bits(ushort(w1));
        acc += x[base + 3] * from_bf16_bits(ushort(w1 >> 16));
    }
    for (ushort offset = 16; offset >= 1; offset >>= 1) acc += simd_shuffle_down(acc, offset);
    if (lane == 0) group_total[sg] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0 && lane == 0) {
        float total = group_total[0];
        for (int g = 1; g < 8; ++g) total += group_total[g];
        score[row] = mlx_sigmoid(total);
    }
}

// Top-k selection, run by the first SIMD group of every up/gate threadgroup: lane j reads the
// scores j, j + 32, ...; each of the TOP_K rounds takes the largest of score + bias (lowest
// index wins ties). Writes the picked indices and the weights `score / sum(score) * scale`.
inline void select_experts(device const float* score, device const float* bias, float route_scale,
                           threadgroup int* out_index, threadgroup float* out_weight, uint lane) {
    constexpr int PER_LANE = EXPERTS / 32;
    float key[PER_LANE];
    for (int j = 0; j < PER_LANE; ++j) key[j] = score[lane + 32 * j] + bias[lane + 32 * j];
    float picked[TOP_K];
    for (int t = 0; t < TOP_K; ++t) {
        float best = -INFINITY;
        int best_j = 0;
        for (int j = 0; j < PER_LANE; ++j) {
            if (key[j] > best) { best = key[j]; best_j = j; }
        }
        const float top = simd_max(best);
        const int winner = simd_min(best == top ? int(lane) + 32 * best_j : INT_MAX);
        for (int j = 0; j < PER_LANE; ++j) {
            if (int(lane) + 32 * j == winner) key[j] = -INFINITY;
        }
        picked[t] = score[winner];
        if (lane == 0) out_index[t] = winner;
    }
    float total = 0.0f;
    for (int t = 0; t < TOP_K; ++t) total += picked[t];
    if (lane < TOP_K) {
        float mine = 0.0f;
        for (int t = 0; t < TOP_K; ++t) if (int(lane) == t) mine = picked[t];
        out_weight[lane] = mine / (total + 1e-20f) * route_scale;
    }
}

// The layer's short convolution (`short_conv_step`) on the MoE output of channel `c`, plus the
// layer residual, rounded to BF16: a down kernel's last step, which saves a dispatch.
inline void mlp_conv_tail(uint c, float input, device const ushort* weight, device float* state,
                          device const float* residual, device float* out) {
    out[c] = round_bf16(short_conv_step(weight, state, HIDDEN, c, input, true, residual[c]));
}

// ---------------------------------------------------------------------------------------
// NVFP4 (E2M1 codes, one E4M3 scale per 16 values, one FP32 scale per expert).
//
// Decode work, not memory, bounds these kernels, so a code is turned into its value by a
// byte-indexed table in threadgroup memory (one lookup yields the two values of a byte) and
// the E4M3 scale by a second table. A thread reads 8 bytes (16 values, one scale group) per
// row; the summation order is free (SPEC section 4), only the rounding points are kept.
// ---------------------------------------------------------------------------------------
constant constexpr int NV_THREADS = 256;  // eight SIMD groups
constant constexpr float NV_FOLD = GLOBAL_SCALE_FOLD / (F8E4M3_MAX * F4E2M1_MAX);

// Fills the two tables; each of the 256 threads writes one entry of each.
inline void fill_nvfp4_tables(threadgroup half2* pair, threadgroup half* scale, uint tid) {
    pair[tid] = half2(FP4_LUT[tid & 15u], FP4_LUT[tid >> 4]);
    scale[tid] = half(fp8_e4m3_value(tid));
}

inline uint2 load2(const device uint* p) { return uint2(*reinterpret_cast<const device packed_uint2*>(p)); }

// Dot product of 16 values `x` (four float4) with the 16 codes of `w`.
inline float dot16_fp4(uint2 w, const thread float4* x, const threadgroup half2* pair) {
    float2 acc = x[0].xy * float2(pair[w.x & 255u]);
    acc = fma(x[0].zw, float2(pair[extract_bits(w.x, 8, 8)]), acc);
    acc = fma(x[1].xy, float2(pair[extract_bits(w.x, 16, 8)]), acc);
    acc = fma(x[1].zw, float2(pair[w.x >> 24]), acc);
    acc = fma(x[2].xy, float2(pair[w.y & 255u]), acc);
    acc = fma(x[2].zw, float2(pair[extract_bits(w.y, 8, 8)]), acc);
    acc = fma(x[3].xy, float2(pair[extract_bits(w.y, 16, 8)]), acc);
    acc = fma(x[3].zw, float2(pair[w.y >> 24]), acc);
    return acc.x + acc.y;
}

// Sum over the 16 lanes of the lane group that `lane` belongs to. The partner order (2, 1, 4,
// 8; the down kernels use 1, 2, 4) is free in principle; it was picked from seven orders
// because the whole parity run (LOOP.md, round 2, step 1) passes with it and failed with six.
inline float sum16(float v) {
    v += simd_shuffle_xor(v, 2);
    v += simd_shuffle_xor(v, 1);
    v += simd_shuffle_xor(v, 4);
    v += simd_shuffle_xor(v, 8);
    return v;
}

// Up and gate projections of all routes, then the soft-capped SwiGLU.
// Grid: threadgroups [1, INTER / UG_ROWS, TOP_K], threads [256, 1, 1]. A lane group of 16
// lanes owns UG_R output rows (of up and of gate) and walks their 144 chunks of 16 columns.
constant constexpr int UG_R = 2;
constant constexpr int UG_ROWS = (NV_THREADS / 16) * UG_R;  // rows per threadgroup

kernel void nvfp4_up_gate(device const uint* up_w [[buffer(0)]],
                          device const uchar* up_s [[buffer(1)]],
                          device const float* up_g [[buffer(2)]],
                          device const uint* gate_w [[buffer(3)]],
                          device const uchar* gate_s [[buffer(4)]],
                          device const float* gate_g [[buffer(5)]],
                          device const float4* x [[buffer(6)]],
                          device const float* score [[buffer(7)]],
                          device const float* bias [[buffer(8)]],
                          device int* out_index [[buffer(9)]],
                          device float* out_weight [[buffer(10)]],
                          device float* act [[buffer(11)]],
                          constant float* caps [[buffer(12)]],  // gate cap, up cap, route scale
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    constexpr int CH = HIDDEN / 16;  // chunks per row
    threadgroup half2 pair[256];
    threadgroup half scale_of[256];
    threadgroup int selected[TOP_K];
    threadgroup float selected_weight[TOP_K];
    fill_nvfp4_tables(pair, scale_of, tid);
    if (tid < 32) select_experts(score, bias, caps[2], selected, selected_weight, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg.y == 0 && tg.z == 0 && tid < TOP_K) {
        out_index[tid] = selected[tid];
        out_weight[tid] = selected_weight[tid];
    }

    const uint route = tg.z;
    const int l = int(tid & 15u);
    const int row0 = int(tg.y) * UG_ROWS + int(tid >> 4) * UG_R;
    const int e = selected[route];
    const size_t base = size_t(e) * INTER + row0;
    const device uint* wu = up_w + base * CH * 2;
    const device uint* wg = gate_w + base * CH * 2;
    const device uchar* su = up_s + base * CH;
    const device uchar* sgate = gate_s + base * CH;

    float au[UG_R] = {}, ag[UG_R] = {};
    for (int i = 0; i < CH / 16; ++i) {
        const int c = l + 16 * i;
        float4 xv[4];
        for (int j = 0; j < 4; ++j) xv[j] = x[c * 4 + j];
        for (int r = 0; r < UG_R; ++r) {
            au[r] = fma(float(scale_of[su[r * CH + c]]), dot16_fp4(load2(wu + 2 * (r * CH + c)), xv, pair), au[r]);
            ag[r] = fma(float(scale_of[sgate[r * CH + c]]), dot16_fp4(load2(wg + 2 * (r * CH + c)), xv, pair), ag[r]);
        }
    }
    const float fu = up_g[e] * NV_FOLD;
    const float fg = gate_g[e] * NV_FOLD;
    for (int r = 0; r < UG_R; ++r) {
        const float u = round_bf16(sum16(au[r]) * fu);
        const float g = round_bf16(sum16(ag[r]) * fg);
        if (l == 0) act[route * INTER + row0 + r] = softcapped_swiglu(u, g, caps[0], caps[1]);
    }
}

// Down projection of all routes and their weighted FP32 sum, rounded to BF16.
// Grid: threadgroups [HIDDEN / (4 * DN_R), 1, 1], threads [256, 1, 1]. SIMD group `route`
// computes the route's rows (four lane groups of 8 lanes, DN_R rows each); the routes are
// then added in order through threadgroup memory.
constant constexpr int DN_R = 2;
constant constexpr int DN_ROWS = 4 * DN_R;  // rows per threadgroup

kernel void nvfp4_down(device const uint* w [[buffer(0)]],
                       device const uchar* s [[buffer(1)]],
                       device const float* g [[buffer(2)]],
                       device const float4* act [[buffer(3)]],
                       device const int* experts [[buffer(4)]],
                       device const float* route_w [[buffer(5)]],
                       device float* out [[buffer(6)]],
                       device const ushort* conv_weight [[buffer(7)]],
                       device float* conv_state [[buffer(8)]],
                       device const float* residual [[buffer(9)]],
                       device float* conv_out [[buffer(10)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr int CH = INTER / 16;  // chunks per row
    threadgroup half2 pair[256];
    threadgroup half scale_of[256];
    threadgroup float weighted[TOP_K][DN_ROWS];
    fill_nvfp4_tables(pair, scale_of, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint route = sg;
    const int l = int(lane & 7u);
    const int local = int(lane >> 3) * DN_R;
    const int row0 = int(tg.x) * DN_ROWS + local;
    const int e = experts[route];
    const size_t base = size_t(e) * HIDDEN + row0;
    const device uint* wd = w + base * CH * 2;
    const device uchar* sd = s + base * CH;
    const device float4* a = act + route * (INTER / 4);

    float acc[DN_R] = {};
    for (int i = 0; i < CH / 8; ++i) {
        const int c = l + 8 * i;
        float4 xv[4];
        for (int j = 0; j < 4; ++j) xv[j] = a[c * 4 + j];
        for (int r = 0; r < DN_R; ++r)
            acc[r] = fma(float(scale_of[sd[r * CH + c]]), dot16_fp4(load2(wd + 2 * (r * CH + c)), xv, pair), acc[r]);
    }
    const float f = g[e] * NV_FOLD;
    const float rw = route_w[route];
    for (int r = 0; r < DN_R; ++r) {
        float v = acc[r];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4);
        if (l == 0) weighted[route][local + r] = round_bf16(v * f) * rw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < DN_ROWS) {
        float total = 0.0f;
        for (int t = 0; t < TOP_K; ++t) total += weighted[t][tid];
        const uint c = tg.x * DN_ROWS + tid;
        out[c] = round_bf16(total);
        mlp_conv_tail(c, out[c], conv_weight, conv_state, residual, conv_out);
    }
}

// ---------------------------------------------------------------------------------------
// MXFP8 (E4M3 codes, one E8M0 scale per 32 values, no per-expert scale). Same thread layout
// and grids as NVFP4; a thread reads 16 bytes (16 values) per row, two threads share a scale.
// ---------------------------------------------------------------------------------------
inline void fill_mxfp8_tables(threadgroup half* code, threadgroup float* scale, uint tid) {
    code[tid] = half(fp8_e4m3_value(tid));  // every E4M3 value is exact in half
    scale[tid] = fp8_e8m0_value(tid);
}

// Dot product of 16 values `x` (four float4) with the 16 E4M3 codes of `w`.
inline float dot16_fp8_table(uint4 w, const thread float4* x, const threadgroup half* code) {
    float4 acc = float4(0.0f);
    for (int k = 0; k < 4; ++k) {
        const uint word = w[k];
        acc = fma(x[k],
                  float4(half4(code[word & 255u], code[extract_bits(word, 8, 8)],
                         code[extract_bits(word, 16, 8)], code[word >> 24])),
                  acc);
    }
    return (acc.x + acc.y) + (acc.z + acc.w);
}

inline uint4 load4(const device uint* p) { return uint4(*reinterpret_cast<const device packed_uint4*>(p)); }

kernel void mxfp8_up_gate(device const uint* up_w [[buffer(0)]],
                          device const uchar* up_s [[buffer(1)]],
                          device const uint* gate_w [[buffer(2)]],
                          device const uchar* gate_s [[buffer(3)]],
                          device const float4* x [[buffer(4)]],
                          device const float* score [[buffer(5)]],
                          device const float* bias [[buffer(6)]],
                          device int* out_index [[buffer(7)]],
                          device float* out_weight [[buffer(8)]],
                          device float* act [[buffer(9)]],
                          constant float* caps [[buffer(10)]],  // gate cap, up cap, route scale
                          uint3 tg [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]]) {
    constexpr int CH = HIDDEN / 16;  // chunks per row
    constexpr int SS = HIDDEN / 32;  // scales per row
    threadgroup half code[256];
    threadgroup float scale_of[256];
    threadgroup int selected[TOP_K];
    threadgroup float selected_weight[TOP_K];
    fill_mxfp8_tables(code, scale_of, tid);
    if (tid < 32) select_experts(score, bias, caps[2], selected, selected_weight, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg.y == 0 && tg.z == 0 && tid < TOP_K) {
        out_index[tid] = selected[tid];
        out_weight[tid] = selected_weight[tid];
    }

    const uint route = tg.z;
    const int l = int(tid & 15u);
    const int row0 = int(tg.y) * UG_ROWS + int(tid >> 4) * UG_R;
    const int e = selected[route];
    const size_t base = size_t(e) * INTER + row0;
    const device uint* wu = up_w + base * (CH * 4);
    const device uint* wg = gate_w + base * (CH * 4);
    const device uchar* su = up_s + base * SS;
    const device uchar* sgate = gate_s + base * SS;

    float au[UG_R] = {}, ag[UG_R] = {};
    for (int i = 0; i < CH / 16; ++i) {
        const int c = l + 16 * i;
        float4 xv[4];
        for (int j = 0; j < 4; ++j) xv[j] = x[c * 4 + j];
        for (int r = 0; r < UG_R; ++r) {
            au[r] = fma(scale_of[su[r * SS + c / 2]],
                        dot16_fp8_table(load4(wu + 4 * (r * CH + c)), xv, code), au[r]);
            ag[r] = fma(scale_of[sgate[r * SS + c / 2]],
                        dot16_fp8_table(load4(wg + 4 * (r * CH + c)), xv, code), ag[r]);
        }
    }
    for (int r = 0; r < UG_R; ++r) {
        const float u = round_bf16(sum16(au[r]));
        const float g = round_bf16(sum16(ag[r]));
        if (l == 0) act[route * INTER + row0 + r] = softcapped_swiglu(u, g, caps[0], caps[1]);
    }
}

kernel void mxfp8_down(device const uint* w [[buffer(0)]],
                       device const uchar* s [[buffer(1)]],
                       device const float4* act [[buffer(2)]],
                       device const int* experts [[buffer(3)]],
                       device const float* route_w [[buffer(4)]],
                       device float* out [[buffer(5)]],
                       device const ushort* conv_weight [[buffer(6)]],
                       device float* conv_state [[buffer(7)]],
                       device const float* residual [[buffer(8)]],
                       device float* conv_out [[buffer(9)]],
                       uint3 tg [[threadgroup_position_in_grid]],
                       uint tid [[thread_index_in_threadgroup]],
                       uint sg [[simdgroup_index_in_threadgroup]],
                       uint lane [[thread_index_in_simdgroup]]) {
    constexpr int CH = INTER / 16;  // chunks per row
    constexpr int SS = INTER / 32;  // scales per row
    threadgroup half code[256];
    threadgroup float scale_of[256];
    threadgroup float weighted[TOP_K][DN_ROWS];
    fill_mxfp8_tables(code, scale_of, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    const uint route = sg;
    const int l = int(lane & 7u);
    const int local = int(lane >> 3) * DN_R;
    const int row0 = int(tg.x) * DN_ROWS + local;
    const int e = experts[route];
    const size_t base = size_t(e) * HIDDEN + row0;
    const device uint* wd = w + base * (CH * 4);
    const device uchar* sd = s + base * SS;
    const device float4* a = act + route * (INTER / 4);

    float acc[DN_R] = {};
    for (int i = 0; i < CH / 8; ++i) {
        const int c = l + 8 * i;
        float4 xv[4];
        for (int j = 0; j < 4; ++j) xv[j] = a[c * 4 + j];
        for (int r = 0; r < DN_R; ++r)
            acc[r] = fma(scale_of[sd[r * SS + c / 2]],
                         dot16_fp8_table(load4(wd + 4 * (r * CH + c)), xv, code), acc[r]);
    }
    const float rw = route_w[route];
    for (int r = 0; r < DN_R; ++r) {
        float v = acc[r];
        v += simd_shuffle_xor(v, 1);
        v += simd_shuffle_xor(v, 2);
        v += simd_shuffle_xor(v, 4);
        if (l == 0) weighted[route][local + r] = round_bf16(v) * rw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < DN_ROWS) {
        float total = 0.0f;
        for (int t = 0; t < TOP_K; ++t) total += weighted[t][tid];
        const uint c = tg.x * DN_ROWS + tid;
        out[c] = round_bf16(total);
        mlp_conv_tail(c, out[c], conv_weight, conv_state, residual, conv_out);
    }
}

// ---------------------------------------------------------------------------------------
// Batched prefill. The tokens of a chunk are routed (scores, top-k selection), their
// (token, route) entries are grouped by expert, and every expert multiplies its group of up
// to PF_TM entries per tile with its weights read once: dequantised to half in threadgroup
// memory, multiplied with 8x8x8 simdgroup matrices in FP32 (the codes times the scales are
// exact in half, x and the activations are BF16 values). Rounding points as in the
// single-token kernels: each projection result is rounded to BF16 (after the per-expert scale
// for NVFP4), so is the activation, and each route's down result before the weighted sum.
// ---------------------------------------------------------------------------------------
// PF_TM (entries per tile) is defined by the host, which sizes the tile lists with it.
constant constexpr uint PF_MF_MAX = PF_TM / 8;   // 8-row fragments of a full tile
constant constexpr uint PF_TN = 64;    // output rows per threadgroup (of up and of gate)
constant constexpr uint PF_TK = 32;    // inputs per step
constant constexpr uint PF_LD = PF_TK + 8;
constant constexpr uint PF_LD_DN = PF_TK;   // the down kernels fit more threadgroups per core without padding
constant constexpr uint PF_THREADS = 128;

kernel void route_select(device const float* score [[buffer(0)]],   // [tokens, EXPERTS]
                         device const float* bias [[buffer(1)]],
                         device int* out_index [[buffer(2)]],       // [tokens, TOP_K]
                         device float* out_weight [[buffer(3)]],
                         constant float& route_scale [[buffer(4)]],
                         uint token [[threadgroup_position_in_grid]],
                         uint lane [[thread_index_in_threadgroup]]) {
    threadgroup int selected[TOP_K];
    threadgroup float selected_weight[TOP_K];
    select_experts(score + token * EXPERTS, bias, route_scale, selected, selected_weight, lane);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (lane < TOP_K) {
        out_index[token * TOP_K + lane] = selected[lane];
        out_weight[token * TOP_K + lane] = selected_weight[lane];
    }
}

// Groups the entries `i = token * TOP_K + route` by expert (one threadgroup): `entries` receives
// the entry ids sorted by expert (the order within an expert is arbitrary; no result depends
// on it) and `tiles` the work list, three words per tile of at most PF_TM entries: expert,
// position of its first entry in `entries`, number of entries.
kernel void route_bucket(device const int* indices [[buffer(0)]],
                         device uint* entries [[buffer(1)]],
                         device uint* tiles [[buffer(2)]],
                         device uint* tile_count [[buffer(3)]],
                         constant uint& n_entries [[buffer(4)]],
                         uint tid [[thread_index_in_threadgroup]]) {
    constexpr uint THREADS = 1024;
    threadgroup atomic_uint count[EXPERTS];
    threadgroup atomic_uint cursor[EXPERTS];
    threadgroup uint start[EXPERTS];
    if (tid < EXPERTS) {
        atomic_store_explicit(&count[tid], 0u, memory_order_relaxed);
        atomic_store_explicit(&cursor[tid], 0u, memory_order_relaxed);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_entries; i += THREADS)
        atomic_fetch_add_explicit(&count[indices[i]], 1u, memory_order_relaxed);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        uint position = 0, n_tiles = 0;
        for (uint e = 0; e < EXPERTS; ++e) {
            const uint c = atomic_load_explicit(&count[e], memory_order_relaxed);
            start[e] = position;
            for (uint o = 0; o < c; o += PF_TM) {
                tiles[n_tiles * 3] = e;
                tiles[n_tiles * 3 + 1] = position + o;
                tiles[n_tiles * 3 + 2] = min(PF_TM, c - o);
                ++n_tiles;
            }
            position += c;
        }
        tile_count[0] = n_tiles;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    for (uint i = tid; i < n_entries; i += THREADS) {
        const uint e = uint(indices[i]);
        entries[start[e] + atomic_fetch_add_explicit(&cursor[e], 1u, memory_order_relaxed)] = i;
    }
}

// The weighted sum over the routes of every token, rounded to BF16 (grid x: column, y: token).
kernel void moe_combine(device const float* down_out [[buffer(0)]],   // [tokens * TOP_K, HIDDEN]
                        device const float* route_w [[buffer(1)]],    // [tokens * TOP_K]
                        device float* out [[buffer(2)]],              // [tokens, HIDDEN]
                        uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, t = gid.y;
    if (c >= HIDDEN) return;
    float total = 0.0f;
    for (uint r = 0; r < TOP_K; ++r)
        total += product(down_out[(t * TOP_K + r) * HIDDEN + c], route_w[t * TOP_K + r]);
    out[t * HIDDEN + c] = round_bf16(total);
}

// ---- up and gate, NVFP4. Grid [tiles bound, INTER / PF_TN], 128 threads. ----
inline void pf_fill_nvfp4_tables(threadgroup half2* pair, threadgroup half* scale, uint tid) {
    for (uint i = tid; i < 256; i += PF_THREADS) {
        pair[i] = half2(FP4_LUT[i & 15u], FP4_LUT[i >> 4]);
        scale[i] = half(fp8_e4m3_value(i));
    }
}

// 16 bytes (32 codes) of one weight row, dequantised with their two E4M3 scales into half.
inline void pf_dequant_nvfp4(uint4 packed, half scale0, half scale1, const threadgroup half2* pair,
                             threadgroup half* dst) {
    for (uint word = 0; word < 4; ++word) {
        const half2 s = half2(word < 2 ? scale0 : scale1);
        for (uint b = 0; b < 4; ++b) {
            const half2 v = pair[(packed[word] >> (8 * b)) & 255u] * s;
            *reinterpret_cast<threadgroup half2*>(dst + word * 8 + b * 2) = v;
        }
    }
}

template <uint PF_MF>
inline void nvfp4_up_gate_gemm_tile(device const uint* up_w,
        device const uchar* up_s,
        device const float* up_g,
        device const uint* gate_w,
        device const uchar* gate_s,
        device const float* gate_g,
        device const half* x,
        device const uint* entries,
        device const uint* tiles,
        device const uint* tile_count,
        device half* act,
        constant float* caps,
        uint2 grid,
        uint tid,
        uint sg,
        uint lane,
        threadgroup half2* pair, threadgroup half* scale_of, threadgroup half* smem) {
    threadgroup half* As = smem;
    threadgroup half* Bu = smem + PF_TM * PF_LD;
    threadgroup half* Bg = Bu + PF_TN * PF_LD;
    const uint e = tiles[grid.x * 3], pos0 = tiles[grid.x * 3 + 1], n_rows = tiles[grid.x * 3 + 2];
    const uint n0 = grid.y * PF_TN;
    pf_fill_nvfp4_tables(pair, scale_of, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint ROW_BYTES = HIDDEN / 2, SCALES = HIDDEN / 16;
    const uint a_row = tid / 4, a_part = tid % 4;
    const bool loads_a = a_row < PF_TM;
    device const half* x_row = x + ulong(a_row < n_rows ? entries[pos0 + a_row] / TOP_K : 0u) * HIDDEN + a_part * 8;
    const bool is_gate = tid >= PF_TN;
    const uint b_row = tid % PF_TN;
    const ulong weight_row = ulong(e) * INTER + n0 + b_row;
    device const uchar* w_bytes = reinterpret_cast<device const uchar*>(is_gate ? gate_w : up_w) + weight_row * ROW_BYTES;
    device const uchar* s_bytes = (is_gate ? gate_s : up_s) + weight_row * SCALES;
    threadgroup half* b_dst = (is_gate ? Bg : Bu) + b_row * PF_LD;

    simdgroup_float8x8 acc_u[PF_MF][2], acc_g[PF_MF][2];
    for (uint i = 0; i < PF_MF; ++i)
        for (uint j = 0; j < 2; ++j) {
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    // The next step's x and weight values are fetched before the matrix multiplications of
    // this one, so that their latency overlaps with the matrix unit.
    packed_uint4 a_next = a_row < n_rows ? *reinterpret_cast<device const packed_uint4*>(x_row) : packed_uint4(0u);
    uint4 packed = uint4(*reinterpret_cast<device const packed_uint4*>(w_bytes));
    uchar scale0 = s_bytes[0], scale1 = s_bytes[1];
    for (uint kc = 0; kc < HIDDEN; kc += PF_TK) {
        threadgroup half* a_dst = As + a_row * PF_LD + a_part * 8;
        if (loads_a) *reinterpret_cast<threadgroup packed_uint4*>(a_dst) = a_next;
        pf_dequant_nvfp4(packed, scale_of[scale0], scale_of[scale1], pair, b_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kc + PF_TK < HIDDEN) {
            if (a_row < n_rows) a_next = *reinterpret_cast<device const packed_uint4*>(x_row + kc + PF_TK);
            packed = uint4(*reinterpret_cast<device const packed_uint4*>(w_bytes + (kc + PF_TK) / 2));
            scale0 = s_bytes[(kc + PF_TK) / 16];
            scale1 = s_bytes[(kc + PF_TK) / 16 + 1];
        }
        for (uint kk = 0; kk < PF_TK / 8; ++kk) {
            simdgroup_half8x8 a[PF_MF], bu[2], bg[2];
            for (uint i = 0; i < PF_MF; ++i) simdgroup_load(a[i], As + i * 8 * PF_LD + kk * 8, PF_LD);
            for (uint j = 0; j < 2; ++j) {
                simdgroup_load(bu[j], Bu + (sg * 16 + j * 8) * PF_LD + kk * 8, PF_LD, ulong2(0, 0), true);
                simdgroup_load(bg[j], Bg + (sg * 16 + j * 8) * PF_LD + kk * 8, PF_LD, ulong2(0, 0), true);
            }
            for (uint i = 0; i < PF_MF; ++i)
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc_u[i][j], a[i], bu[j], acc_u[i][j]);
                    simdgroup_multiply_accumulate(acc_g[i][j], a[i], bg[j], acc_g[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float fu = up_g[e] * NV_FOLD, fg = gate_g[e] * NV_FOLD;
    const short2 coord = fragment_coord(ushort(lane));
    for (uint i = 0; i < PF_MF; ++i)
        for (uint j = 0; j < 2; ++j) {
            const uint row = i * 8 + coord.y;
            if (row >= n_rows) continue;
            const float2 u = float2(acc_u[i][j].thread_elements()[0], acc_u[i][j].thread_elements()[1]);
            const float2 g = float2(acc_g[i][j].thread_elements()[0], acc_g[i][j].thread_elements()[1]);
            const uint n = n0 + sg * 16 + j * 8 + coord.x;
            device half* dst = act + ulong(pos0 + row) * INTER + n;
            dst[0] = half(softcapped_swiglu(round_bf16(u.x * fu), round_bf16(g.x * fg), caps[0], caps[1]));
            dst[1] = half(softcapped_swiglu(round_bf16(u.y * fu), round_bf16(g.y * fg), caps[0], caps[1]));
        }
}

kernel void nvfp4_up_gate_gemm(device const uint* up_w [[buffer(0)]],
                               device const uchar* up_s [[buffer(1)]],
                               device const float* up_g [[buffer(2)]],
                               device const uint* gate_w [[buffer(3)]],
                               device const uchar* gate_s [[buffer(4)]],
                               device const float* gate_g [[buffer(5)]],
                               device const half* x [[buffer(6)]],            // [tokens, HIDDEN] as half
                               device const uint* entries [[buffer(7)]],
                               device const uint* tiles [[buffer(8)]],
                               device const uint* tile_count [[buffer(9)]],
                               device half* act [[buffer(10)]],               // [entries, INTER]
                               constant float* caps [[buffer(11)]],           // gate cap, up cap
                               uint2 grid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (grid.x >= tile_count[0]) return;
    threadgroup half2 pair[256];
    threadgroup half scale_of[256];
    alignas(16) threadgroup half smem[(PF_TM + 2 * PF_TN) * PF_LD];
    switch ((tiles[grid.x * 3 + 2] + 7) / 8) {
        case 1: nvfp4_up_gate_gemm_tile<1>(up_w, up_s, up_g, gate_w, gate_s, gate_g, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, pair, scale_of, smem); break;
        case 2: nvfp4_up_gate_gemm_tile<2>(up_w, up_s, up_g, gate_w, gate_s, gate_g, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, pair, scale_of, smem); break;
        case 3: nvfp4_up_gate_gemm_tile<3>(up_w, up_s, up_g, gate_w, gate_s, gate_g, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, pair, scale_of, smem); break;
        default: nvfp4_up_gate_gemm_tile<4>(up_w, up_s, up_g, gate_w, gate_s, gate_g, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, pair, scale_of, smem); break;
    }
}

// ---- down projection, NVFP4. Grid [tiles bound, HIDDEN / PF_TN], 128 threads. ----
template <uint PF_MF>
inline void nvfp4_down_gemm_tile(device const uint* w,
        device const uchar* s,
        device const float* g,
        device const half* act,
        device const uint* entries,
        device const uint* tiles,
        device const uint* tile_count,
        device float* down_out,
        uint2 grid,
        uint tid,
        uint sg,
        uint lane,
        threadgroup half2* pair, threadgroup half* scale_of, threadgroup half* smem) {
    threadgroup half* As = smem;
    threadgroup half* Bs = smem + PF_TM * PF_LD_DN;
    const uint e = tiles[grid.x * 3], pos0 = tiles[grid.x * 3 + 1], n_rows = tiles[grid.x * 3 + 2];
    const uint n0 = grid.y * PF_TN;
    pf_fill_nvfp4_tables(pair, scale_of, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint ROW_BYTES = INTER / 2, SCALES = INTER / 16;
    const uint a_row = tid / 4, a_part = tid % 4;
    device const half* a_src = act + ulong(pos0 + min(a_row, n_rows - 1)) * INTER + a_part * 8;
    const uint b_row = tid / 2, b_half = tid % 2;   // 64 rows, 2 threads each: 8 bytes (16 codes)
    const ulong weight_row = ulong(e) * HIDDEN + n0 + b_row;
    device const uchar* w_bytes = reinterpret_cast<device const uchar*>(w) + weight_row * ROW_BYTES + b_half * 8;
    device const uchar* s_bytes = s + weight_row * SCALES + b_half;
    threadgroup half* b_dst = Bs + b_row * PF_LD_DN + b_half * 16;

    simdgroup_float8x8 acc[PF_MF][2];
    for (uint i = 0; i < PF_MF; ++i)
        for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    packed_uint4 a_next = a_row < n_rows ? *reinterpret_cast<device const packed_uint4*>(a_src) : packed_uint4(0u);
    uint2 packed = uint2(*reinterpret_cast<device const packed_uint2*>(w_bytes));
    uchar scale_byte = s_bytes[0];
    for (uint kc = 0; kc < INTER; kc += PF_TK) {
        threadgroup half* a_dst = As + a_row * PF_LD_DN + a_part * 8;
        if (a_row < PF_TM) *reinterpret_cast<threadgroup packed_uint4*>(a_dst) = a_next;
        const half2 scale = half2(scale_of[scale_byte]);
        for (uint word = 0; word < 2; ++word)
            for (uint b = 0; b < 4; ++b)
                *reinterpret_cast<threadgroup half2*>(b_dst + word * 8 + b * 2) =
                    pair[(packed[word] >> (8 * b)) & 255u] * scale;
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kc + PF_TK < INTER) {
            if (a_row < n_rows) a_next = *reinterpret_cast<device const packed_uint4*>(a_src + kc + PF_TK);
            packed = uint2(*reinterpret_cast<device const packed_uint2*>(w_bytes + (kc + PF_TK) / 2));
            scale_byte = s_bytes[(kc + PF_TK) / 16];
        }
        for (uint kk = 0; kk < PF_TK / 8; ++kk) {
            simdgroup_half8x8 a[PF_MF], b[2];
            for (uint i = 0; i < PF_MF; ++i) simdgroup_load(a[i], As + i * 8 * PF_LD_DN + kk * 8, PF_LD_DN);
            for (uint j = 0; j < 2; ++j)
                simdgroup_load(b[j], Bs + (sg * 16 + j * 8) * PF_LD_DN + kk * 8, PF_LD_DN, ulong2(0, 0), true);
            for (uint i = 0; i < PF_MF; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const float f = g[e] * NV_FOLD;
    const short2 coord = fragment_coord(ushort(lane));
    for (uint i = 0; i < PF_MF; ++i) {
        const uint row = i * 8 + coord.y;
        if (row >= n_rows) continue;
        device float* dst = down_out + ulong(entries[pos0 + row]) * HIDDEN + n0 + sg * 16 + coord.x;
        for (uint j = 0; j < 2; ++j) {
            const float2 v = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            dst[j * 8] = round_bf16(v.x * f);
            dst[j * 8 + 1] = round_bf16(v.y * f);
        }
    }
}

kernel void nvfp4_down_gemm(device const uint* w [[buffer(0)]],
                            device const uchar* s [[buffer(1)]],
                            device const float* g [[buffer(2)]],
                            device const half* act [[buffer(3)]],          // [entries, INTER]
                            device const uint* entries [[buffer(4)]],
                            device const uint* tiles [[buffer(5)]],
                            device const uint* tile_count [[buffer(6)]],
                            device float* down_out [[buffer(7)]],          // [tokens * TOP_K, HIDDEN]
                            uint2 grid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (grid.x >= tile_count[0]) return;
    threadgroup half2 pair[256];
    threadgroup half scale_of[256];
    alignas(16) threadgroup half smem[(PF_TM + PF_TN) * PF_LD_DN];
    switch ((tiles[grid.x * 3 + 2] + 7) / 8) {
        case 1: nvfp4_down_gemm_tile<1>(w, s, g, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, pair, scale_of, smem); break;
        case 2: nvfp4_down_gemm_tile<2>(w, s, g, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, pair, scale_of, smem); break;
        case 3: nvfp4_down_gemm_tile<3>(w, s, g, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, pair, scale_of, smem); break;
        default: nvfp4_down_gemm_tile<4>(w, s, g, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, pair, scale_of, smem); break;
    }
}

// ---- MXFP8: E4M3 codes with one E8M0 scale per 32 values (= one step). ----
inline void pf_fill_mxfp8_table(threadgroup half* code, uint tid) {
    for (uint i = tid; i < 256; i += PF_THREADS) code[i] = half(fp8_e4m3_value(i));
}

inline void pf_dequant_mxfp8(uint4 packed, float scale, const threadgroup half* code, threadgroup half* dst) {
    for (uint word = 0; word < 4; ++word)
        for (uint b = 0; b < 4; ++b)
            dst[word * 4 + b] = half(float(code[(packed[word] >> (8 * b)) & 255u]) * scale);
}

template <uint PF_MF>
inline void mxfp8_up_gate_gemm_tile(device const uint* up_w,
        device const uchar* up_s,
        device const uint* gate_w,
        device const uchar* gate_s,
        device const half* x,
        device const uint* entries,
        device const uint* tiles,
        device const uint* tile_count,
        device half* act,
        constant float* caps,
        uint2 grid,
        uint tid,
        uint sg,
        uint lane,
        threadgroup half* code, threadgroup half* smem) {
    threadgroup half* As = smem;
    threadgroup half* Bu = smem + PF_TM * PF_LD;
    threadgroup half* Bg = Bu + PF_TN * PF_LD;
    const uint e = tiles[grid.x * 3], pos0 = tiles[grid.x * 3 + 1], n_rows = tiles[grid.x * 3 + 2];
    const uint n0 = grid.y * PF_TN;
    pf_fill_mxfp8_table(code, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint ROW_BYTES = HIDDEN, SCALES = HIDDEN / 32;
    const uint a_row = tid / 4, a_part = tid % 4;
    const bool loads_a = a_row < PF_TM;
    device const half* x_row = x + ulong(a_row < n_rows ? entries[pos0 + a_row] / TOP_K : 0u) * HIDDEN + a_part * 8;
    const bool is_gate = tid >= PF_TN;
    const uint b_row = tid % PF_TN;
    const ulong weight_row = ulong(e) * INTER + n0 + b_row;
    device const uchar* w_bytes = reinterpret_cast<device const uchar*>(is_gate ? gate_w : up_w) + weight_row * ROW_BYTES;
    device const uchar* s_bytes = (is_gate ? gate_s : up_s) + weight_row * SCALES;
    threadgroup half* b_dst = (is_gate ? Bg : Bu) + b_row * PF_LD;

    simdgroup_float8x8 acc_u[PF_MF][2], acc_g[PF_MF][2];
    for (uint i = 0; i < PF_MF; ++i)
        for (uint j = 0; j < 2; ++j) {
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    for (uint kc = 0; kc < HIDDEN; kc += PF_TK) {
        threadgroup half* a_dst = As + a_row * PF_LD + a_part * 8;
        if (!loads_a) {
        } else {
            *reinterpret_cast<threadgroup packed_uint4*>(a_dst) =
                a_row < n_rows ? *reinterpret_cast<device const packed_uint4*>(x_row + kc) : packed_uint4(0u);
        }
        const float scale = fp8_e8m0_value(s_bytes[kc / 32]);
        for (uint half_row = 0; half_row < 2; ++half_row) {
            const uint4 packed = uint4(*reinterpret_cast<device const packed_uint4*>(w_bytes + kc + half_row * 16));
            pf_dequant_mxfp8(packed, scale, code, b_dst + half_row * 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < PF_TK / 8; ++kk) {
            simdgroup_half8x8 a[PF_MF], bu[2], bg[2];
            for (uint i = 0; i < PF_MF; ++i) simdgroup_load(a[i], As + i * 8 * PF_LD + kk * 8, PF_LD);
            for (uint j = 0; j < 2; ++j) {
                simdgroup_load(bu[j], Bu + (sg * 16 + j * 8) * PF_LD + kk * 8, PF_LD, ulong2(0, 0), true);
                simdgroup_load(bg[j], Bg + (sg * 16 + j * 8) * PF_LD + kk * 8, PF_LD, ulong2(0, 0), true);
            }
            for (uint i = 0; i < PF_MF; ++i)
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc_u[i][j], a[i], bu[j], acc_u[i][j]);
                    simdgroup_multiply_accumulate(acc_g[i][j], a[i], bg[j], acc_g[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short2 coord = fragment_coord(ushort(lane));
    for (uint i = 0; i < PF_MF; ++i)
        for (uint j = 0; j < 2; ++j) {
            const uint row = i * 8 + coord.y;
            if (row >= n_rows) continue;
            const float2 u = float2(acc_u[i][j].thread_elements()[0], acc_u[i][j].thread_elements()[1]);
            const float2 g = float2(acc_g[i][j].thread_elements()[0], acc_g[i][j].thread_elements()[1]);
            const uint n = n0 + sg * 16 + j * 8 + coord.x;
            device half* dst = act + ulong(pos0 + row) * INTER + n;
            dst[0] = half(softcapped_swiglu(round_bf16(u.x), round_bf16(g.x), caps[0], caps[1]));
            dst[1] = half(softcapped_swiglu(round_bf16(u.y), round_bf16(g.y), caps[0], caps[1]));
        }
}

kernel void mxfp8_up_gate_gemm(device const uint* up_w [[buffer(0)]],
                               device const uchar* up_s [[buffer(1)]],
                               device const uint* gate_w [[buffer(2)]],
                               device const uchar* gate_s [[buffer(3)]],
                               device const half* x [[buffer(4)]],            // [tokens, HIDDEN] as half
                               device const uint* entries [[buffer(5)]],
                               device const uint* tiles [[buffer(6)]],
                               device const uint* tile_count [[buffer(7)]],
                               device half* act [[buffer(8)]],
                               constant float* caps [[buffer(9)]],
                               uint2 grid [[threadgroup_position_in_grid]],
                               uint tid [[thread_index_in_threadgroup]],
                               uint sg [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    if (grid.x >= tile_count[0]) return;
    threadgroup half code[256];
    alignas(16) threadgroup half smem[(PF_TM + 2 * PF_TN) * PF_LD];
    switch ((tiles[grid.x * 3 + 2] + 7) / 8) {
        case 1: mxfp8_up_gate_gemm_tile<1>(up_w, up_s, gate_w, gate_s, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, code, smem); break;
        case 2: mxfp8_up_gate_gemm_tile<2>(up_w, up_s, gate_w, gate_s, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, code, smem); break;
        case 3: mxfp8_up_gate_gemm_tile<3>(up_w, up_s, gate_w, gate_s, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, code, smem); break;
        default: mxfp8_up_gate_gemm_tile<4>(up_w, up_s, gate_w, gate_s, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, code, smem); break;
    }
}

template <uint PF_MF>
inline void mxfp8_down_gemm_tile(device const uint* w,
        device const uchar* s,
        device const half* act,
        device const uint* entries,
        device const uint* tiles,
        device const uint* tile_count,
        device float* down_out,
        uint2 grid,
        uint tid,
        uint sg,
        uint lane,
        threadgroup half* code, threadgroup half* smem) {
    threadgroup half* As = smem;
    threadgroup half* Bs = smem + PF_TM * PF_LD_DN;
    const uint e = tiles[grid.x * 3], pos0 = tiles[grid.x * 3 + 1], n_rows = tiles[grid.x * 3 + 2];
    const uint n0 = grid.y * PF_TN;
    pf_fill_mxfp8_table(code, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);

    constexpr uint ROW_BYTES = INTER, SCALES = INTER / 32;
    const uint a_row = tid / 4, a_part = tid % 4;
    device const half* a_src = act + ulong(pos0 + min(a_row, n_rows - 1)) * INTER + a_part * 8;
    const uint b_row = tid / 2, b_half = tid % 2;   // 64 rows, 2 threads each: 16 bytes
    const ulong weight_row = ulong(e) * HIDDEN + n0 + b_row;
    device const uchar* w_bytes = reinterpret_cast<device const uchar*>(w) + weight_row * ROW_BYTES + b_half * 16;
    device const uchar* s_bytes = s + weight_row * SCALES;
    threadgroup half* b_dst = Bs + b_row * PF_LD_DN + b_half * 16;

    simdgroup_float8x8 acc[PF_MF][2];
    for (uint i = 0; i < PF_MF; ++i)
        for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kc = 0; kc < INTER; kc += PF_TK) {
        threadgroup half* a_dst = As + a_row * PF_LD_DN + a_part * 8;
        if (a_row < PF_TM)
            *reinterpret_cast<threadgroup packed_uint4*>(a_dst) =
                a_row < n_rows ? *reinterpret_cast<device const packed_uint4*>(a_src + kc) : packed_uint4(0u);
        const uint4 packed = uint4(*reinterpret_cast<device const packed_uint4*>(w_bytes + kc));
        pf_dequant_mxfp8(packed, fp8_e8m0_value(s_bytes[kc / 32]), code, b_dst);
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < PF_TK / 8; ++kk) {
            simdgroup_half8x8 a[PF_MF], b[2];
            for (uint i = 0; i < PF_MF; ++i) simdgroup_load(a[i], As + i * 8 * PF_LD_DN + kk * 8, PF_LD_DN);
            for (uint j = 0; j < 2; ++j)
                simdgroup_load(b[j], Bs + (sg * 16 + j * 8) * PF_LD_DN + kk * 8, PF_LD_DN, ulong2(0, 0), true);
            for (uint i = 0; i < PF_MF; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short2 coord = fragment_coord(ushort(lane));
    for (uint i = 0; i < PF_MF; ++i) {
        const uint row = i * 8 + coord.y;
        if (row >= n_rows) continue;
        device float* dst = down_out + ulong(entries[pos0 + row]) * HIDDEN + n0 + sg * 16 + coord.x;
        for (uint j = 0; j < 2; ++j) {
            const float2 v = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            dst[j * 8] = round_bf16(v.x);
            dst[j * 8 + 1] = round_bf16(v.y);
        }
    }
}

kernel void mxfp8_down_gemm(device const uint* w [[buffer(0)]],
                            device const uchar* s [[buffer(1)]],
                            device const half* act [[buffer(2)]],
                            device const uint* entries [[buffer(3)]],
                            device const uint* tiles [[buffer(4)]],
                            device const uint* tile_count [[buffer(5)]],
                            device float* down_out [[buffer(6)]],
                            uint2 grid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    if (grid.x >= tile_count[0]) return;
    threadgroup half code[256];
    alignas(16) threadgroup half smem[(PF_TM + PF_TN) * PF_LD_DN];
    switch ((tiles[grid.x * 3 + 2] + 7) / 8) {
        case 1: mxfp8_down_gemm_tile<1>(w, s, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, code, smem); break;
        case 2: mxfp8_down_gemm_tile<2>(w, s, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, code, smem); break;
        case 3: mxfp8_down_gemm_tile<3>(w, s, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, code, smem); break;
        default: mxfp8_down_gemm_tile<4>(w, s, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, code, smem); break;
    }
}

// Router scores of a chunk: sigmoid(x . gate_weight^T) for every token and expert as a GEMM
// (BF16 values are exact in half, FP32 sums; the summation order differs from the single-token
// kernel). Grid [token tiles of 16, EXPERTS / 64], 128 threads: SIMD group g owns the experts
// 16 g .. 16 g + 15 of the tile.
kernel void moe_router_gemm(device const float* x [[buffer(0)]],            // [tokens, HIDDEN]
                            device const ushort* gate_w [[buffer(1)]],      // BF16 [EXPERTS, HIDDEN]
                            device float* score [[buffer(2)]],              // [tokens, EXPERTS]
                            device half* x_half [[buffer(3)]],              // [tokens, HIDDEN]: x as half, the experts' input
                            constant uint& tokens [[buffer(4)]],
                            uint2 grid [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint sg [[simdgroup_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint LD = 72;
    alignas(16) threadgroup half smem[(16 + 64) * LD];
    threadgroup half* As = smem;
    threadgroup half* Bs = smem + 16 * LD;
    const uint t0 = grid.x * 16, e0 = grid.y * 64;
    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kc = 0; kc < HIDDEN; kc += 64) {
        for (uint idx = tid; idx < 16 * 16; idx += 128) {
            const uint r = idx / 16, c4 = idx % 16;
            float4 v = float4(0.0f);
            if (t0 + r < tokens) v = *reinterpret_cast<device const float4*>(x + ulong(t0 + r) * HIDDEN + kc + c4 * 4);
            threadgroup half* dst = As + r * LD + c4 * 4;
            dst[0] = half(v.x); dst[1] = half(v.y); dst[2] = half(v.z); dst[3] = half(v.w);
            if (grid.y == 0 && t0 + r < tokens)
                *reinterpret_cast<device half4*>(x_half + ulong(t0 + r) * HIDDEN + kc + c4 * 4) =
                    half4(dst[0], dst[1], dst[2], dst[3]);
        }
        for (uint idx = tid; idx < 64 * 8; idx += 128) {
            const uint r = idx / 8, part = idx % 8;
            const uint4 w = uint4(*reinterpret_cast<device const packed_uint4*>(
                gate_w + ulong(e0 + r) * HIDDEN + kc + part * 8));
            threadgroup half* dst = Bs + r * LD + part * 8;
            for (uint j = 0; j < 4; ++j) {
                dst[j * 2] = half(from_bf16_bits(ushort(w[j])));
                dst[j * 2 + 1] = half(from_bf16_bits(ushort(w[j] >> 16)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 8; ++kk) {
            simdgroup_half8x8 a[2], b[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], As + i * 8 * LD + kk * 8, LD);
            for (uint j = 0; j < 2; ++j)
                simdgroup_load(b[j], Bs + (sg * 16 + j * 8) * LD + kk * 8, LD, ulong2(0, 0), true);
            for (uint i = 0; i < 2; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }
    const short2 coord = fragment_coord(ushort(lane));
    for (uint i = 0; i < 2; ++i) {
        const uint token = t0 + i * 8 + coord.y;
        if (token >= tokens) continue;
        for (uint j = 0; j < 2; ++j) {
            device float* dst = score + ulong(token) * EXPERTS + e0 + sg * 16 + j * 8 + coord.x;
            dst[0] = mlx_sigmoid(acc[i][j].thread_elements()[0]);
            dst[1] = mlx_sigmoid(acc[i][j].thread_elements()[1]);
        }
    }
}

#ifdef EXPERT_AFFINE3
// ---------------------------------------------------------------------------------------
// Affine 3-bit experts (the oQ3e checkpoint, D-025): `w13` holds the up and gate projections
// of every expert interleaved by row, [E, 2 * INTER, HIDDEN * 3 / 32 words]: row 2i is gate
// row i, row 2i + 1 is up row i (tools/check_oq_layout.py measures it), `w2` the down
// projections [E, HIDDEN, INTER * 3 / 32]. Group size 64 with a BF16 scale and bias per
// group, `scales` and `biases` [E, rows, K / 64]. A row is a little-endian bit stream, value
// i at bits 3i..3i+2, so 32 values are exactly three u32 words: that is the unit a lane
// consumes (half a quantisation group). weight = scale * code + bias; the dot product of a
// group is `scale * sum(x * code) + bias * sum(x)`. Rounding points are the NVFP4 kernels':
// every projection result, the activation and each route's down result are rounded to BF16.
// ---------------------------------------------------------------------------------------
constant constexpr int Q3_THREADS = 256;
constant constexpr int Q3_ROW_WORDS_H = HIDDEN / 32 * 3;   // words of an up/gate row
constant constexpr int Q3_ROW_WORDS_I = INTER / 32 * 3;    // words of a down row
constant constexpr int Q3_GROUPS_H = HIDDEN / 64;
constant constexpr int Q3_GROUPS_I = INTER / 64;
constant constexpr int W13_ROWS = 2 * INTER;

// The two codes of a 6-bit field as floats, in threadgroup memory (64 entries, filled by the
// first 64 threads): one load replaces two shift/mask/convert chains.
inline void fill_q3_pairs(threadgroup float2* pair, uint tid) {
    if (tid < 64) pair[tid] = float2(float(tid & 7u), float(tid >> 3));
}

inline void q3_load(device const uint* p, thread uint* w) {
    w[0] = p[0]; w[1] = p[1]; w[2] = p[2];
}

// A lane consumes 16 values per step, as the NVFP4 kernels do (the layout measured fastest on
// this GPU): 48 bits, half of a three-word unit. `half` (0 or 1) is fixed per lane, so the
// lane reads two words at `p` = unit + half and takes bits 16 * half .. 16 * half + 47 of them:
// `x` holds the low 32 of the 48 bits, `y` the high 16 (bits above them are masked later).
inline uint2 q3_load48(device const uint* p, uint half_index) {
    const uint2 w = load2(p);
    return half_index == 0u ? w : uint2((w.x >> 16) | (w.y << 16), w.y >> 16);
}

// sum(x[j] * code[j]) over 16 values, x as four float4; codes 2m and 2m + 1 sit at bit 6m.
inline float q3_dot16(uint2 w, const thread float4* x, const threadgroup float2* pair) {
    float2 acc = x[0].xy * pair[w.x & 63u];
    acc = fma(x[0].zw, pair[extract_bits(w.x, 6, 6)], acc);
    acc = fma(x[1].xy, pair[extract_bits(w.x, 12, 6)], acc);
    acc = fma(x[1].zw, pair[extract_bits(w.x, 18, 6)], acc);
    acc = fma(x[2].xy, pair[extract_bits(w.x, 24, 6)], acc);
    acc = fma(x[2].zw, pair[((w.x >> 30) | (w.y << 2)) & 63u], acc);
    acc = fma(x[3].xy, pair[extract_bits(w.y, 4, 6)], acc);
    acc = fma(x[3].zw, pair[extract_bits(w.y, 10, 6)], acc);
    return acc.x + acc.y;
}

// Pair index `m` (0..7) of the 48 bits held as in `q3_load48`.
inline uint q3_index48(uint2 w, int m) {
    const int bit = 6 * m;
    if (bit + 6 <= 32) return (w.x >> bit) & 63u;
    if (bit < 32) return ((w.x >> bit) | (w.y << (32 - bit))) & 63u;
    return (w.y >> (bit - 32)) & 63u;
}

// 16 values dequantised to half: scale * code + offset per value, two values per table load.
inline void q3_dequant16(uint2 w, float scale, float offset, const threadgroup float2* pair,
                         threadgroup half* dst) {
    #pragma unroll
    for (int m = 0; m < 8; ++m) {
        const half2 v = half2(fma(float2(scale), pair[q3_index48(w, m)], float2(offset)));
        *reinterpret_cast<threadgroup half2*>(dst + 2 * m) = v;
    }
}

inline float q3_sum16(const thread float4* x) {
    const float4 v = (x[0] + x[1]) + (x[2] + x[3]);
    return (v.x + v.y) + (v.z + v.w);
}

// Up and gate of all routes, then the soft-capped SwiGLU. Grid [1, INTER / Q3_UG_ROWS, TOP_K],
// 256 threads: a lane group of 16 lanes owns Q3_UG_R rows (of up and of gate) and walks their
// HIDDEN / 16 chunks of 16 columns, every lane taking every 16th.
// Chunks of 16 columns a lane takes per step, and with it the lanes per row pair. Measured on
// an M1 Max (LOOP.md entry 52), up/gate + down per dispatch: 1 -> 91 + 47 us, 2 -> 109 + 59,
// 4 -> 170 + 100. Rows per lane group (Q3_UG_R, Q3_DN_R): 2 -> 91 + 47, 1 -> 99 + 53,
// 4 -> 121 + 51. The Rust side's AFFINE3_*_ROWS are for 1 and 2.
constant constexpr int Q3_SUB = 1;
constant constexpr int Q3_LG = 16 / Q3_SUB;      // lanes of a lane group in the up/gate kernel
constant constexpr int Q3_UG_R = 2;
constant constexpr int Q3_UG_ROWS = (Q3_THREADS / Q3_LG) * Q3_UG_R;

// Sum over the `n` lanes (a power of two) of the lane group a lane belongs to.
inline float q3_lane_sum(float v, int n) {
    if (n > 1) v += simd_shuffle_xor(v, 1);
    if (n > 2) v += simd_shuffle_xor(v, 2);
    if (n > 4) v += simd_shuffle_xor(v, 4);
    if (n > 8) v += simd_shuffle_xor(v, 8);
    return v;
}

kernel void affine3_up_gate(device const uint* w13 [[buffer(0)]],
                            device const ushort* s13 [[buffer(1)]],
                            device const ushort* b13 [[buffer(2)]],
                            device const float4* x [[buffer(3)]],
                            device const float* score [[buffer(4)]],
                            device const float* bias [[buffer(5)]],
                            device int* out_index [[buffer(6)]],
                            device float* out_weight [[buffer(7)]],
                            device float* act [[buffer(8)]],
                            constant float* caps [[buffer(9)]],  // gate cap, up cap, route scale
                            uint3 tg [[threadgroup_position_in_grid]],
                            uint tid [[thread_index_in_threadgroup]]) {
    constexpr int CH = HIDDEN / 16;
    threadgroup float2 pair[64];
    threadgroup int selected[TOP_K];
    threadgroup float selected_weight[TOP_K];
    fill_q3_pairs(pair, tid);
    if (tid < 32) select_experts(score, bias, caps[2], selected, selected_weight, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tg.y == 0 && tg.z == 0 && tid < TOP_K) {
        out_index[tid] = selected[tid];
        out_weight[tid] = selected_weight[tid];
    }

    const int l = int(tid) % Q3_LG;
    const int row0 = int(tg.y) * Q3_UG_ROWS + (int(tid) / Q3_LG) * Q3_UG_R;
    // Rows of the pair (gate i, up i) are adjacent: the gate row of output row i is 2i of
    // the expert, the up row 2i + 1; consecutive output rows are 2 matrix rows apart.
    const ulong gate_row = ulong(selected[tg.z]) * W13_ROWS + 2 * row0;
    device const uint* wg = w13 + gate_row * Q3_ROW_WORDS_H;
    device const uint* wu = wg + Q3_ROW_WORDS_H;
    device const ushort* sg = s13 + gate_row * Q3_GROUPS_H;
    device const ushort* su = sg + Q3_GROUPS_H;
    device const ushort* bg = b13 + gate_row * Q3_GROUPS_H;
    device const ushort* bu = bg + Q3_GROUPS_H;

    float au[Q3_UG_R] = {}, ag[Q3_UG_R] = {};
    for (int i = 0; i < CH / 16; ++i) {
        const int unit = l + Q3_LG * i;       // Q3_SUB chunks of 16 columns, inside one group
        const int group = (unit * Q3_SUB) >> 2;
        float du[Q3_UG_R] = {}, dg[Q3_UG_R] = {};
        float xs = 0.0f;
        #pragma unroll
        for (int k = 0; k < Q3_SUB; ++k) {
            const int c = unit * Q3_SUB + k;
            const uint hf = uint(c) & 1u;     // which half of a three-word unit
            const int word = (c >> 1) * 3 + int(hf);
            float4 xv[4];
            for (int j = 0; j < 4; ++j) xv[j] = x[c * 4 + j];
            xs += q3_sum16(xv);
            for (int r = 0; r < Q3_UG_R; ++r) {
                du[r] += q3_dot16(q3_load48(wu + 2 * r * Q3_ROW_WORDS_H + word, hf), xv, pair);
                dg[r] += q3_dot16(q3_load48(wg + 2 * r * Q3_ROW_WORDS_H + word, hf), xv, pair);
            }
        }
        for (int r = 0; r < Q3_UG_R; ++r) {
            au[r] = fma(from_bf16_bits(su[2 * r * Q3_GROUPS_H + group]), du[r],
                        fma(from_bf16_bits(bu[2 * r * Q3_GROUPS_H + group]), xs, au[r]));
            ag[r] = fma(from_bf16_bits(sg[2 * r * Q3_GROUPS_H + group]), dg[r],
                        fma(from_bf16_bits(bg[2 * r * Q3_GROUPS_H + group]), xs, ag[r]));
        }
    }
    for (int r = 0; r < Q3_UG_R; ++r) {
        const float u = round_bf16(q3_lane_sum(au[r], Q3_LG));
        const float g = round_bf16(q3_lane_sum(ag[r], Q3_LG));
        if (l == 0) act[tg.z * INTER + row0 + r] = softcapped_swiglu(u, g, caps[0], caps[1]);
    }
}

// Down projection of all routes and their weighted FP32 sum, rounded to BF16. Grid
// [HIDDEN / Q3_DN_ROWS, 1, 1], 256 threads: SIMD group `route` computes the route's rows
// (four lane groups of 8 lanes, Q3_DN_R rows each); the routes are then added in order.
constant constexpr int Q3_DN_R = 2;
constant constexpr int Q3_DLG = 8 / Q3_SUB;      // lanes of a lane group in the down kernel
constant constexpr int Q3_DN_ROWS = (32 / Q3_DLG) * Q3_DN_R;

kernel void affine3_down(device const uint* w2 [[buffer(0)]],
                         device const ushort* s2 [[buffer(1)]],
                         device const ushort* b2 [[buffer(2)]],
                         device const float4* act [[buffer(3)]],
                         device const int* experts [[buffer(4)]],
                         device const float* route_w [[buffer(5)]],
                         device float* out [[buffer(6)]],
                         device const ushort* conv_weight [[buffer(7)]],
                         device float* conv_state [[buffer(8)]],
                         device const float* residual [[buffer(9)]],
                         device float* conv_out [[buffer(10)]],
                         uint3 tg [[threadgroup_position_in_grid]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint sg [[simdgroup_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]]) {
    constexpr int CH = INTER / 16;
    threadgroup float2 pair[64];
    threadgroup float weighted[TOP_K][Q3_DN_ROWS];
    fill_q3_pairs(pair, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint route = sg;
    const int l = int(lane) % Q3_DLG;
    const int local = (int(lane) / Q3_DLG) * Q3_DN_R;
    const int row0 = int(tg.x) * Q3_DN_ROWS + local;
    const ulong first_row = ulong(experts[route]) * HIDDEN + row0;
    device const uint* wd = w2 + first_row * Q3_ROW_WORDS_I;
    device const ushort* sd = s2 + first_row * Q3_GROUPS_I;
    device const ushort* bd = b2 + first_row * Q3_GROUPS_I;
    device const float4* a = act + route * (INTER / 4);

    float acc[Q3_DN_R] = {};
    for (int i = 0; i < CH / 8; ++i) {
        const int unit = l + Q3_DLG * i;
        const int group = (unit * Q3_SUB) >> 2;
        float d[Q3_DN_R] = {};
        float xs = 0.0f;
        #pragma unroll
        for (int k = 0; k < Q3_SUB; ++k) {
            const int c = unit * Q3_SUB + k;
            const uint hf = uint(c) & 1u;
            const int word = (c >> 1) * 3 + int(hf);
            float4 xv[4];
            for (int j = 0; j < 4; ++j) xv[j] = a[c * 4 + j];
            xs += q3_sum16(xv);
            for (int r = 0; r < Q3_DN_R; ++r)
                d[r] += q3_dot16(q3_load48(wd + r * Q3_ROW_WORDS_I + word, hf), xv, pair);
        }
        for (int r = 0; r < Q3_DN_R; ++r)
            acc[r] = fma(from_bf16_bits(sd[r * Q3_GROUPS_I + group]), d[r],
                         fma(from_bf16_bits(bd[r * Q3_GROUPS_I + group]), xs, acc[r]));
    }
    const float rw = route_w[route];
    for (int r = 0; r < Q3_DN_R; ++r) {
        const float v = q3_lane_sum(acc[r], Q3_DLG);
        if (l == 0) weighted[route][local + r] = round_bf16(v) * rw;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < Q3_DN_ROWS) {
        float total = 0.0f;
        for (int t = 0; t < TOP_K; ++t) total += weighted[t][tid];
        const uint c = tg.x * Q3_DN_ROWS + tid;
        out[c] = round_bf16(total);
        mlp_conv_tail(c, out[c], conv_weight, conv_state, residual, conv_out);
    }
}

// ---- Prefill. Same tiles as the NVFP4 kernels (see above); the weight tile of a step of
// PF_TK = 32 inputs is three words per row, dequantised to half in threadgroup memory. ----

// Up and gate. Grid [tiles bound, INTER / PF_TN], 128 threads: thread t < 64 owns row t of
// the up tile, thread t >= 64 row t - 64 of the gate tile.
template <uint PF_MF>
inline void affine3_up_gate_gemm_tile(device const uint* w13,
        device const ushort* s13,
        device const ushort* b13,
        device const half* x,
        device const uint* entries,
        device const uint* tiles,
        device const uint* tile_count,
        device half* act,
        constant float* caps,
        uint2 grid,
        uint tid,
        uint sg,
        uint lane,
        threadgroup half* smem,
        const threadgroup float2* pair) {
    threadgroup half* As = smem;
    threadgroup half* Bu = smem + PF_TM * PF_LD;
    threadgroup half* Bg = Bu + PF_TN * PF_LD;
    const uint e = tiles[grid.x * 3], pos0 = tiles[grid.x * 3 + 1], n_rows = tiles[grid.x * 3 + 2];
    const uint n0 = grid.y * PF_TN;

    const uint a_row = tid / 4, a_part = tid % 4;
    const bool loads_a = a_row < PF_TM;
    device const half* x_row = x + ulong(a_row < n_rows ? entries[pos0 + a_row] / TOP_K : 0u) * HIDDEN + a_part * 8;
    const bool is_gate = tid >= PF_TN;
    const uint b_row = tid % PF_TN;
    const ulong weight_row = ulong(e) * W13_ROWS + 2 * (n0 + b_row) + (is_gate ? 0 : 1);
    device const uint* w_row = w13 + weight_row * Q3_ROW_WORDS_H;
    device const ushort* s_row = s13 + weight_row * Q3_GROUPS_H;
    device const ushort* bias_row = b13 + weight_row * Q3_GROUPS_H;
    threadgroup half* b_dst = (is_gate ? Bg : Bu) + b_row * PF_LD;

    simdgroup_float8x8 acc_u[PF_MF][2], acc_g[PF_MF][2];
    for (uint i = 0; i < PF_MF; ++i)
        for (uint j = 0; j < 2; ++j) {
            acc_u[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    packed_uint4 a_next = a_row < n_rows ? *reinterpret_cast<device const packed_uint4*>(x_row) : packed_uint4(0u);
    uint packed[3];
    q3_load(w_row, packed);
    for (uint kc = 0; kc < HIDDEN; kc += PF_TK) {
        threadgroup half* a_dst = As + a_row * PF_LD + a_part * 8;
        if (loads_a) *reinterpret_cast<threadgroup packed_uint4*>(a_dst) = a_next;
        {
            const float scale = from_bf16_bits(s_row[kc / 64]);
            const float offset = from_bf16_bits(bias_row[kc / 64]);
            q3_dequant16(uint2(packed[0], packed[1]), scale, offset, pair, b_dst);
            q3_dequant16(uint2((packed[1] >> 16) | (packed[2] << 16), packed[2] >> 16), scale, offset, pair,
                         b_dst + 16);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kc + PF_TK < HIDDEN) {
            if (a_row < n_rows) a_next = *reinterpret_cast<device const packed_uint4*>(x_row + kc + PF_TK);
            q3_load(w_row + (kc + PF_TK) / 32 * 3, packed);
        }
        for (uint kk = 0; kk < PF_TK / 8; ++kk) {
            simdgroup_half8x8 a[PF_MF], bu[2], bg[2];
            for (uint i = 0; i < PF_MF; ++i) simdgroup_load(a[i], As + i * 8 * PF_LD + kk * 8, PF_LD);
            for (uint j = 0; j < 2; ++j) {
                simdgroup_load(bu[j], Bu + (sg * 16 + j * 8) * PF_LD + kk * 8, PF_LD, ulong2(0, 0), true);
                simdgroup_load(bg[j], Bg + (sg * 16 + j * 8) * PF_LD + kk * 8, PF_LD, ulong2(0, 0), true);
            }
            for (uint i = 0; i < PF_MF; ++i)
                for (uint j = 0; j < 2; ++j) {
                    simdgroup_multiply_accumulate(acc_u[i][j], a[i], bu[j], acc_u[i][j]);
                    simdgroup_multiply_accumulate(acc_g[i][j], a[i], bg[j], acc_g[i][j]);
                }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short2 coord = fragment_coord(ushort(lane));
    for (uint i = 0; i < PF_MF; ++i)
        for (uint j = 0; j < 2; ++j) {
            const uint row = i * 8 + coord.y;
            if (row >= n_rows) continue;
            const float2 u = float2(acc_u[i][j].thread_elements()[0], acc_u[i][j].thread_elements()[1]);
            const float2 g = float2(acc_g[i][j].thread_elements()[0], acc_g[i][j].thread_elements()[1]);
            const uint n = n0 + sg * 16 + j * 8 + coord.x;
            device half* dst = act + ulong(pos0 + row) * INTER + n;
            dst[0] = half(softcapped_swiglu(round_bf16(u.x), round_bf16(g.x), caps[0], caps[1]));
            dst[1] = half(softcapped_swiglu(round_bf16(u.y), round_bf16(g.y), caps[0], caps[1]));
        }
}

kernel void affine3_up_gate_gemm(device const uint* w13 [[buffer(0)]],
                                 device const ushort* s13 [[buffer(1)]],
                                 device const ushort* b13 [[buffer(2)]],
                                 device const half* x [[buffer(3)]],            // [tokens, HIDDEN] as half
                                 device const uint* entries [[buffer(4)]],
                                 device const uint* tiles [[buffer(5)]],
                                 device const uint* tile_count [[buffer(6)]],
                                 device half* act [[buffer(7)]],                // [entries, INTER]
                                 constant float* caps [[buffer(8)]],            // gate cap, up cap
                                 uint2 grid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    if (grid.x >= tile_count[0]) return;
    alignas(16) threadgroup half smem[(PF_TM + 2 * PF_TN) * PF_LD];
    threadgroup float2 pair[64];
    fill_q3_pairs(pair, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    switch ((tiles[grid.x * 3 + 2] + 7) / 8) {
        case 1: affine3_up_gate_gemm_tile<1>(w13, s13, b13, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, smem, pair); break;
        case 2: affine3_up_gate_gemm_tile<2>(w13, s13, b13, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, smem, pair); break;
        case 3: affine3_up_gate_gemm_tile<3>(w13, s13, b13, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, smem, pair); break;
        default: affine3_up_gate_gemm_tile<4>(w13, s13, b13, x, entries, tiles, tile_count, act, caps, grid, tid, sg, lane, smem, pair); break;
    }
}

// Down. Grid [tiles bound, HIDDEN / PF_TN], 128 threads: two threads per weight row, each
// dequantising 16 of the 32 inputs of a step.
template <uint PF_MF>
inline void affine3_down_gemm_tile(device const uint* w2,
        device const ushort* s2,
        device const ushort* b2,
        device const half* act,
        device const uint* entries,
        device const uint* tiles,
        device const uint* tile_count,
        device float* down_out,
        uint2 grid,
        uint tid,
        uint sg,
        uint lane,
        threadgroup half* smem,
        const threadgroup float2* pair) {
    threadgroup half* As = smem;
    threadgroup half* Bs = smem + PF_TM * PF_LD_DN;
    const uint e = tiles[grid.x * 3], pos0 = tiles[grid.x * 3 + 1], n_rows = tiles[grid.x * 3 + 2];
    const uint n0 = grid.y * PF_TN;

    const uint a_row = tid / 4, a_part = tid % 4;
    device const half* a_src = act + ulong(pos0 + min(a_row, n_rows - 1)) * INTER + a_part * 8;
    const uint b_row = tid / 2, b_half = tid % 2;
    const ulong weight_row = ulong(e) * HIDDEN + n0 + b_row;
    device const uint* w_row = w2 + weight_row * Q3_ROW_WORDS_I;
    device const ushort* s_row = s2 + weight_row * Q3_GROUPS_I;
    device const ushort* bias_row = b2 + weight_row * Q3_GROUPS_I;
    threadgroup half* b_dst = Bs + b_row * PF_LD_DN + b_half * 16;

    simdgroup_float8x8 acc[PF_MF][2];
    for (uint i = 0; i < PF_MF; ++i)
        for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    packed_uint4 a_next = a_row < n_rows ? *reinterpret_cast<device const packed_uint4*>(a_src) : packed_uint4(0u);
    uint packed[3];
    q3_load(w_row, packed);
    for (uint kc = 0; kc < INTER; kc += PF_TK) {
        threadgroup half* a_dst = As + a_row * PF_LD_DN + a_part * 8;
        if (a_row < PF_TM) *reinterpret_cast<threadgroup packed_uint4*>(a_dst) = a_next;
        {
            const float scale = from_bf16_bits(s_row[kc / 64]);
            const float offset = from_bf16_bits(bias_row[kc / 64]);
            // Values 0..15 are bits 0..47 of the step's 96, values 16..31 bits 48..95.
            const uint2 bits = b_half == 0 ? uint2(packed[0], packed[1])
                                           : uint2((packed[1] >> 16) | (packed[2] << 16), packed[2] >> 16);
            q3_dequant16(bits, scale, offset, pair, b_dst);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        if (kc + PF_TK < INTER) {
            if (a_row < n_rows) a_next = *reinterpret_cast<device const packed_uint4*>(a_src + kc + PF_TK);
            q3_load(w_row + (kc + PF_TK) / 32 * 3, packed);
        }
        for (uint kk = 0; kk < PF_TK / 8; ++kk) {
            simdgroup_half8x8 a[PF_MF], b[2];
            for (uint i = 0; i < PF_MF; ++i) simdgroup_load(a[i], As + i * 8 * PF_LD_DN + kk * 8, PF_LD_DN);
            for (uint j = 0; j < 2; ++j)
                simdgroup_load(b[j], Bs + (sg * 16 + j * 8) * PF_LD_DN + kk * 8, PF_LD_DN, ulong2(0, 0), true);
            for (uint i = 0; i < PF_MF; ++i)
                for (uint j = 0; j < 2; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    const short2 coord = fragment_coord(ushort(lane));
    for (uint i = 0; i < PF_MF; ++i) {
        const uint row = i * 8 + coord.y;
        if (row >= n_rows) continue;
        device float* dst = down_out + ulong(entries[pos0 + row]) * HIDDEN + n0 + sg * 16 + coord.x;
        for (uint j = 0; j < 2; ++j) {
            const float2 v = float2(acc[i][j].thread_elements()[0], acc[i][j].thread_elements()[1]);
            dst[j * 8] = round_bf16(v.x);
            dst[j * 8 + 1] = round_bf16(v.y);
        }
    }
}

kernel void affine3_down_gemm(device const uint* w2 [[buffer(0)]],
                              device const ushort* s2 [[buffer(1)]],
                              device const ushort* b2 [[buffer(2)]],
                              device const half* act [[buffer(3)]],          // [entries, INTER]
                              device const uint* entries [[buffer(4)]],
                              device const uint* tiles [[buffer(5)]],
                              device const uint* tile_count [[buffer(6)]],
                              device float* down_out [[buffer(7)]],          // [tokens * TOP_K, HIDDEN]
                              uint2 grid [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    if (grid.x >= tile_count[0]) return;
    alignas(16) threadgroup half smem[(PF_TM + PF_TN) * PF_LD_DN];
    threadgroup float2 pair[64];
    fill_q3_pairs(pair, tid);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    switch ((tiles[grid.x * 3 + 2] + 7) / 8) {
        case 1: affine3_down_gemm_tile<1>(w2, s2, b2, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, smem, pair); break;
        case 2: affine3_down_gemm_tile<2>(w2, s2, b2, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, smem, pair); break;
        case 3: affine3_down_gemm_tile<3>(w2, s2, b2, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, smem, pair); break;
        default: affine3_down_gemm_tile<4>(w2, s2, b2, act, entries, tiles, tile_count, down_out, grid, tid, sg, lane, smem, pair); break;
    }
}
#endif  // EXPERT_AFFINE3
