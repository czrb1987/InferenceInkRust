// Small FP32 blocks around attention and the MoE: the attention-input mix and norms, the message
// controllers, the layer short convolutions, with token-grid and GEMM versions for the batched
// prefill. Every kernel is one dispatch; all of them are specialised to the model width (HIDDEN)
// and checked on the Rust side.

#define HIDDEN 2304u
#define MAX_STATES 8u                        // saved blocks + the partial
#define GATE_RANK 64u
#define GATE_THREADS 64u                     // threads per group of controller_gate
#define CONV_WIDTH 4u
#define CONV_THREADS 256u
#define NORM_READS 4u                        // values per thread in the norm and mix kernels
#define NORM_THREADS 576u                    // HIDDEN / NORM_READS: 18 SIMD groups

struct MixParams {
    uint n_blocks;   // saved block states; the partial is the last state
    uint eps_bits;
    // Batched prefill: grid row `y` is a token; its blocks, partial and output rows start this
    // many floats further (all zero for a single token).
    uint blocks_stride;
    uint partial_stride;
    uint out_stride;
};

constant constexpr uint MIX_THREADS = 576;   // HIDDEN / 4: one float4 per thread and state
constant constexpr float MIX_SCORE_SCALE = 0.020833333333333332f;   // 2304 ** -0.5 as FP32

// AttentionResidual (`_attention_residual`, normalize_values = true): states are RMS-normalised
// without weight in FP32, scored against each query, softmax over the states, and the output
// is the score-weighted sum of the normalised states. out is [Q, HIDDEN]. With Q = 4 the same
// kernel is the message bank readout of `TextModel.__call__`, which differs from the residual
// only in the softmax: the readout's is `softmax_single_row` (fast exp, multiplication by the
// reciprocal of the sum), the residual's the composite max / exp / sum / divide.
//
// One pass over the states: thread t holds the float4 columns t + 576 j of every state in
// registers and accumulates the sum of squares and the dot product with every query; the
// score is `dot * inverse_rms`, so the normalised state is never formed. The order of the FP32
// sums is free (SPEC section 4). Rows are read as float4: bindings are 16-byte aligned.
template <uint Q>
kernel void attention_mix(device const float4* blocks [[buffer(0)]],
                          device const float4* partial [[buffer(1)]],
                          device const float4* query [[buffer(2)]],
                          device float4* out [[buffer(3)]],
                          constant MixParams& p [[buffer(4)]],
                          uint2 grid [[threadgroup_position_in_grid]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr bool readout = Q == 4;
    const uint layer = grid.x, token = grid.y;
    constexpr uint J = 1;
    constexpr uint ROW = HIDDEN / 4;   // float4 per row
    constexpr uint GROUPS = MIX_THREADS / 32;
    constexpr uint VALUES = Q + 1;   // per state: sum of squares, one dot per query
    threadgroup float group_sum[GROUPS][MAX_STATES * VALUES];
    threadgroup float total[MAX_STATES * VALUES];
    threadgroup float weights[MAX_STATES][Q];   // softmax weight * inverse rms
    const uint n_states = p.n_blocks + 1;
    const float eps = as_type<float>(p.eps_bits);
    // Grid row `layer` mixes with the queries of the layer-th layer (the message readout of
    // all core layers in one dispatch); every other mix has a grid of one.
    query += layer * Q * ROW;
    out += layer * Q * ROW + token * (p.out_stride / 4);
    blocks += token * (p.blocks_stride / 4);
    partial += token * (p.partial_stride / 4);

    float4 q[Q][J];
    for (uint k = 0; k < Q; ++k)
        for (uint j = 0; j < J; ++j) q[k][j] = query[k * ROW + tid + MIX_THREADS * j];
    float4 v[MAX_STATES][J];
    // Branch-free: every state slot is loaded (states past the last re-read the partial and are
    // ignored later), so the loads overlap instead of waiting at every branch.
    #pragma unroll
    for (uint n = 0; n < MAX_STATES; ++n) {
        device const float4* state = n < p.n_blocks ? blocks + n * ROW : partial;
        for (uint j = 0; j < J; ++j) v[n][j] = state[tid + MIX_THREADS * j];
    }
    #pragma unroll
    for (uint n = 0; n < MAX_STATES; ++n) {
        float4 sums[VALUES] = {};
        for (uint j = 0; j < J; ++j) {
            sums[0] = fma(v[n][j], v[n][j], sums[0]);
            for (uint k = 0; k < Q; ++k) sums[k + 1] = fma(v[n][j], q[k][j], sums[k + 1]);
        }
        // States past the last are not read later; their reductions are skipped (the branch is uniform).
        if (n < n_states) {
            for (uint i = 0; i < VALUES; ++i) {
                const float sum = simd_sum((sums[i].x + sums[i].y) + (sums[i].z + sums[i].w));
                if (lane == 0) group_sum[simd_group][n * VALUES + i] = sum;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n_states * VALUES) {
        float sum = 0.0f;
        for (uint g = 0; g < GROUPS; ++g) sum += group_sum[g][tid];
        total[tid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    // Softmax over the states: lane n of the first SIMD group owns state n.
    if (simd_group == 0) {
        const bool live = lane < n_states;
        const float inverse = live ? precise::rsqrt(total[lane * VALUES] / float(HIDDEN) + eps) : 0.0f;
        for (uint k = 0; k < Q; ++k) {
            const float score = live ? total[lane * VALUES + 1 + k] * inverse * MIX_SCORE_SCALE : -INFINITY;
            const float top = simd_max(score);
            const float e = live ? (readout ? fast::exp(score - top) : precise::exp(score - top)) : 0.0f;
            const float sum = simd_sum(e);
            if (lane < MAX_STATES)
                weights[lane][k] = (readout ? e * (1.0f / sum) : e / sum) * inverse;
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);

    #pragma unroll
    for (uint k = 0; k < Q; ++k) {
        for (uint j = 0; j < J; ++j) {
            float4 result = float4(0.0f);
            #pragma unroll
            for (uint n = 0; n < MAX_STATES; ++n)
                result = fma(float4(weights[n][k]), v[n][j], result);
            out[k * ROW + tid + MIX_THREADS * j] = result;
        }
    }
}

// One instantiation per query count: 1 (sliding attention, MLP, final), 3 (global attention)
// and 4 (message bank).
template [[host_name("attention_mix_1")]] kernel decltype(attention_mix<1>) attention_mix<1>;
template [[host_name("attention_mix_3")]] kernel decltype(attention_mix<3>) attention_mix<3>;
template [[host_name("attention_mix_4")]] kernel decltype(attention_mix<4>) attention_mix<4>;

// ---------------------------------------------------------------------------------------
// `attention_mix_1` followed by `rms_norm_rows` over its single output row, in one dispatch
// (a visit's mix and the norm that follows it directly: sliding attention without messages,
// and the MLP input without messages). The mix is the same code and the same arithmetic as
// above; the norm is `rms_norm_rows` for one row, fed with the mix result still in registers
// (the very FP32 values the standalone mix would have stored), so both outputs are bit for bit
// those of the two kernels. Buffers: blocks, partial, query, out (the mix row, still
// written), the four checkpoint shards, the norm output; `params` is the five words of
// `MixParams` followed by the table of `rms_norm_rows` (eps bits, strides, one row).
// ---------------------------------------------------------------------------------------
kernel void attention_mix_norm_1(device const float4* blocks [[buffer(0)]],
                                 device const float4* partial [[buffer(1)]],
                                 device const float4* query [[buffer(2)]],
                                 device float4* out [[buffer(3)]],
                                 device const uchar* shard0 [[buffer(4)]],
                                 device const uchar* shard1 [[buffer(5)]],
                                 device const uchar* shard2 [[buffer(6)]],
                                 device const uchar* shard3 [[buffer(7)]],
                                 device float4* norm_out [[buffer(8)]],
                                 constant uint* params [[buffer(9)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]]) {
    constexpr uint Q = 1;
    constexpr uint ROW = HIDDEN / 4;   // float4 per row
    constexpr uint GROUPS = MIX_THREADS / 32;
    constexpr uint VALUES = Q + 1;
    threadgroup float group_sum[GROUPS][MAX_STATES * VALUES];
    threadgroup float total[MAX_STATES * VALUES];
    threadgroup float weights[MAX_STATES][Q];
    threadgroup float scratch[32];
    const uint n_blocks = params[0];
    const float eps = as_type<float>(params[1]);
    constant uint* t = params + 5 + 3;   // the norm's one row: src row, out row, shard, offset lo, hi, flags
    const uint n_states = n_blocks + 1;

    // Prefetch the norm weight with the other loads: it does not depend on the mix.
    device const packed_ushort4* norm_weight = reinterpret_cast<device const packed_ushort4*>(
        pick_shard(t[2], shard0, shard1, shard2, shard3) + join_offset(t[3], t[4]));
    const ushort4 nw = ushort4(norm_weight[tid]);

    const float4 q = query[tid];
    float4 v[MAX_STATES];
    #pragma unroll
    for (uint n = 0; n < MAX_STATES; ++n) {
        device const float4* state = n < n_blocks ? blocks + n * ROW : partial;
        v[n] = state[tid];
    }
    #pragma unroll
    for (uint n = 0; n < MAX_STATES; ++n) {
        float4 sums[VALUES] = {};
        sums[0] = fma(v[n], v[n], sums[0]);
        sums[1] = fma(v[n], q, sums[1]);
        // States past the last are not read later; their reductions are skipped (the branch is uniform).
        if (n < n_states) {
            for (uint i = 0; i < VALUES; ++i) {
                const float sum = simd_sum((sums[i].x + sums[i].y) + (sums[i].z + sums[i].w));
                if (lane == 0) group_sum[simd_group][n * VALUES + i] = sum;
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid < n_states * VALUES) {
        float sum = 0.0f;
        for (uint g = 0; g < GROUPS; ++g) sum += group_sum[g][tid];
        total[tid] = sum;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simd_group == 0) {
        const bool live = lane < n_states;
        const float inverse = live ? precise::rsqrt(total[lane * VALUES] / float(HIDDEN) + eps) : 0.0f;
        const float score = live ? total[lane * VALUES + 1] * inverse * MIX_SCORE_SCALE : -INFINITY;
        const float top = simd_max(score);
        const float e = live ? precise::exp(score - top) : 0.0f;
        const float sum = simd_sum(e);
        if (lane < MAX_STATES) weights[lane][0] = (e / sum) * inverse;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float4 result = float4(0.0f);
    #pragma unroll
    for (uint n = 0; n < MAX_STATES; ++n) result = fma(float4(weights[n][0]), v[n], result);
    out[tid] = result;

    // rms_norm_rows on that row.
    float acc = result.x * result.x + result.y * result.y + result.z * result.z + result.w * result.w;
    acc = simd_sum(acc);
    if (lane == 0) scratch[simd_group] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float norm_total = 0.0f;
    for (uint g = 0; g < NORM_THREADS / 32; ++g) norm_total += scratch[g];
    const float inverse = precise::rsqrt(norm_total / float(HIDDEN) + as_type<float>(params[5]));
    float4 y = result * inverse;
    if (t[5] != 0) y = float4(round_bf16(y.x), round_bf16(y.y), round_bf16(y.z), round_bf16(y.w));
    y = float4(from_bf16_bits(nw.x), from_bf16_bits(nw.y), from_bf16_bits(nw.z), from_bf16_bits(nw.w)) * y;
    if (t[6] != 0) y = float4(round_bf16(y.x), round_bf16(y.y), round_bf16(y.z), round_bf16(y.w));
    norm_out[t[1] * ROW + tid] = y;
}

// RMS norm with a BF16 weight over rows of FP32, one NORM_THREADS threadgroup per row. The
// four checkpoint shards are bound whole; `table` is [eps bits, source stride, output stride
// (floats between the rows of consecutive tokens, grid row y; 0 for a single token), then per
// row: source row, output row, weight shard, weight byte offset (lo, hi), round_normalized,
// round_output]:
// round_normalized = 1 when the input is BF16, so MLX rounds `x * inverse` before the weight;
// round_output = 1 when the call site casts the result to BF16.
constant constexpr uint NORM_ROW_WORDS = 7;
constant constexpr uint NORM_HEADER_WORDS = 3;

kernel void rms_norm_rows(device const uchar* shard0 [[buffer(0)]],
                          device const uchar* shard1 [[buffer(1)]],
                          device const uchar* shard2 [[buffer(2)]],
                          device const uchar* shard3 [[buffer(3)]],
                          device const float4* src [[buffer(4)]],
                          device float4* out [[buffer(5)]],
                          constant uint* table [[buffer(6)]],
                          uint tid [[thread_index_in_threadgroup]],
                          uint lane [[thread_index_in_simdgroup]],
                          uint simd_group [[simdgroup_index_in_threadgroup]],
                          uint2 grid [[threadgroup_position_in_grid]]) {
    constexpr uint ROW = HIDDEN / 4;
    threadgroup float scratch[32];
    const uint row = grid.x, token = grid.y;
    constant uint* t = table + NORM_HEADER_WORDS + row * NORM_ROW_WORDS;
    src += token * (table[1] / 4);
    out += token * (table[2] / 4);
    const float4 x = src[t[0] * ROW + tid];
    // The weight does not depend on the reduction: load it with x, not after the barrier.
    device const packed_ushort4* weight = reinterpret_cast<device const packed_ushort4*>(
        pick_shard(t[2], shard0, shard1, shard2, shard3) + join_offset(t[3], t[4]));
    const ushort4 w = ushort4(weight[tid]);
    float acc = x.x * x.x + x.y * x.y + x.z * x.z + x.w * x.w;
    acc = simd_sum(acc);
    if (lane == 0) scratch[simd_group] = acc;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint g = 0; g < NORM_THREADS / 32; ++g) total += scratch[g];
    const float inverse = precise::rsqrt(total / float(HIDDEN) + as_type<float>(table[0]));
    float4 y = x * inverse;
    if (t[5] != 0) y = float4(round_bf16(y.x), round_bf16(y.y), round_bf16(y.z), round_bf16(y.w));
    y = float4(from_bf16_bits(w.x), from_bf16_bits(w.y), from_bf16_bits(w.z), from_bf16_bits(w.w)) * y;
    if (t[6] != 0) y = float4(round_bf16(y.x), round_bf16(y.y), round_bf16(y.z), round_bf16(y.w));
    out[t[1] * ROW + tid] = y;
}

// `product` (common.metal): the reference computes `(1 - forget) * x + gain * message` as four
// separate array operations, so every product is rounded on its own.

// MessageController, stage 1 of 2, for several sites at once: one NORM_THREADS threadgroup per
// row of a site's down projection (grid [GATE_RANK, sites]). pair = [rms_norm(x),
// rms_norm(message)] is cast to BF16 (the reference runs the projection as a BF16 matmul) and
// multiplied by the BF16 `down` matrix [64, 2 * HIDDEN]; the sum is rounded to BF16:
// hidden[site, row]. A thread owns 8 consecutive columns of the 2 * HIDDEN-wide pair (the
// first HIDDEN come from x, the others from the message), so each group recomputes the two
// normalisations from the same values it multiplies. `table` is [eps bits, sites, x stride,
// message stride, output stride (floats between consecutive tokens; used by the batched
// kernels below, 0 here), tokens (batched kernels), then per site: x row, message row, output row, shard, down offset
// (lo, hi), forget offset (lo, hi), gain offset (lo, hi)]; the tensors of one site live in one
// shard.
constant constexpr uint CONTROLLER_SITE_WORDS = 10;
constant constexpr uint CONTROLLER_HEADER_WORDS = 6;   // + tokens, used by the batched kernels
constant constexpr uint CONTROLLER_PAIR_THREADS = 2 * HIDDEN / 8;   // 576

kernel void controller_down(device const uchar* shard0 [[buffer(0)]],
                            device const uchar* shard1 [[buffer(1)]],
                            device const uchar* shard2 [[buffer(2)]],
                            device const uchar* shard3 [[buffer(3)]],
                            device const float* x_in [[buffer(4)]],
                            device const float* message_in [[buffer(5)]],
                            device float* hidden [[buffer(6)]],   // [sites, 64]
                            constant uint* table [[buffer(7)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint lane [[thread_index_in_simdgroup]],
                            uint simd_group [[simdgroup_index_in_threadgroup]],
                            uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float square_sums[CONTROLLER_PAIR_THREADS / 32];
    threadgroup float products[CONTROLLER_PAIR_THREADS / 32];
    const uint row = group.x, site = group.y;
    constant uint* t = table + CONTROLLER_HEADER_WORDS + site * CONTROLLER_SITE_WORDS;
    device const float* x = x_in;
    device const float* message = message_in;
    const bool from_x = tid < CONTROLLER_PAIR_THREADS / 2;
    device const float4* source = reinterpret_cast<device const float4*>(
        from_x ? x + t[0] * HIDDEN + tid * 8 : message + t[1] * HIDDEN + (tid - CONTROLLER_PAIR_THREADS / 2) * 8);
    const float4 a = source[0], b = source[1];
    device const packed_uint4* down = reinterpret_cast<device const packed_uint4*>(
        pick_shard(t[3], shard0, shard1, shard2, shard3) + join_offset(t[4], t[5]) + ulong(row) * (2 * HIDDEN * 2));
    const uint4 weights = uint4(down[tid]);

    float square = dot(a, a) + dot(b, b);
    square = simd_sum(square);
    if (lane == 0) square_sums[simd_group] = square;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // The first half of the SIMD groups hold x, the second half the message.
    constexpr uint HALF = CONTROLLER_PAIR_THREADS / 64;
    float total = 0.0f;
    for (uint g = 0; g < HALF; ++g) total += square_sums[(from_x ? 0 : HALF) + g];
    const float inverse = precise::rsqrt(total / float(HIDDEN) + as_type<float>(table[0]));

    const float values[8] = {a.x, a.y, a.z, a.w, b.x, b.y, b.z, b.w};
    float dot_sum = 0.0f;
    #pragma unroll
    for (uint j = 0; j < 8; ++j) {
        const uint word = weights[j / 2];
        const float w = j % 2 == 0 ? from_bf16_bits(ushort(word)) : from_bf16_bits(ushort(word >> 16));
        dot_sum = fma(w, round_bf16(values[j] * inverse), dot_sum);
    }
    dot_sum = simd_sum(dot_sum);
    if (lane == 0) products[simd_group] = dot_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (tid == 0) {
        float sum = 0.0f;
        for (uint g = 0; g < CONTROLLER_PAIR_THREADS / 32; ++g) sum += products[g];
        hidden[site * GATE_RANK + row] = round_bf16(sum);
    }
}

// MessageController, stage 2 of 2, for several sites (grid [HIDDEN / 64, sites]): one thread
// per output element, `out = (1 - tanh(forget)) * x + tanh(gain) * message` with the two
// gates computed in FP32 from the 64 hidden values.
kernel void controller_gate(device const uchar* shard0 [[buffer(0)]],
                            device const uchar* shard1 [[buffer(1)]],
                            device const uchar* shard2 [[buffer(2)]],
                            device const uchar* shard3 [[buffer(3)]],
                            device const float* x_in [[buffer(4)]],
                            device const float* message_in [[buffer(5)]],
                            device const float* hidden [[buffer(6)]],   // [sites, 64]
                            device float* out [[buffer(7)]],
                            constant uint* table [[buffer(8)]],
                            uint tid [[thread_index_in_threadgroup]],
                            uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float shared_hidden[GATE_RANK];
    const uint site = group.y;
    constant uint* t = table + CONTROLLER_HEADER_WORDS + site * CONTROLLER_SITE_WORDS;
    device const float* x = x_in;
    device const float* message = message_in;
    // Everything that does not depend on the hidden values is loaded before the barrier that waits
    // for them: the two weight rows (128 bytes each), x and the message.
    const uint i = group.x * GATE_THREADS + tid;
    device const uchar* shard = pick_shard(t[3], shard0, shard1, shard2, shard3);
    device const packed_uint4* forget = reinterpret_cast<device const packed_uint4*>(
        shard + join_offset(t[6], t[7]) + ulong(i) * (GATE_RANK * 2));
    device const packed_uint4* gain = reinterpret_cast<device const packed_uint4*>(
        shard + join_offset(t[8], t[9]) + ulong(i) * (GATE_RANK * 2));
    uint4 f[GATE_RANK / 8], g[GATE_RANK / 8];
    #pragma unroll
    for (uint v = 0; v < GATE_RANK / 8; ++v) {
        f[v] = uint4(forget[v]);
        g[v] = uint4(gain[v]);
    }
    const float x_value = x[t[0] * HIDDEN + i], message_value = message[t[1] * HIDDEN + i];
    if (tid < GATE_RANK) shared_hidden[tid] = hidden[site * GATE_RANK + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float forget_sum = 0.0f, gain_sum = 0.0f;
    #pragma unroll
    for (uint v = 0; v < GATE_RANK / 8; ++v) {
        #pragma unroll
        for (uint j = 0; j < 4; ++j) {
            const float h0 = shared_hidden[v * 8 + 2 * j], h1 = shared_hidden[v * 8 + 2 * j + 1];
            forget_sum = fma(from_bf16_bits(ushort(f[v][j])), h0, forget_sum);
            forget_sum = fma(from_bf16_bits(ushort(f[v][j] >> 16)), h1, forget_sum);
            gain_sum = fma(from_bf16_bits(ushort(g[v][j])), h0, gain_sum);
            gain_sum = fma(from_bf16_bits(ushort(g[v][j] >> 16)), h1, gain_sum);
        }
    }
    // fast::tanh as in controller_gate_gemm: absolute error <= 2.4e-7 against precise::tanh.
    out[t[2] * HIDDEN + i] = product(1.0f - fast::tanh(forget_sum), x_value)
                           + product(fast::tanh(gain_sum), message_value);
}

struct ConvParams {
    uint channels;
    uint has_residual;
    uint round_output;   // 1: the call site wants a BF16 result
};

// ShortConvolution, kernel 4, one thread per channel, x of one row (BF16 values held in FP32).
// `state` holds the 3 previous rows (FP32) and is advanced in place: a thread only ever
// touches its own channel. With has_residual = 0 the `residual` binding is not read.
kernel void short_conv(device const ushort* weight [[buffer(0)]],   // BF16 [channels, 4, 1]
                       device const float* x [[buffer(1)]],
                       device float* state [[buffer(2)]],           // [3, channels]
                       device const float* residual [[buffer(3)]],
                       device float* out [[buffer(4)]],
                       constant ConvParams& p [[buffer(5)]],
                       uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    const float result = short_conv_step(weight, state, p.channels, c, x[c], p.has_residual != 0,
                                         p.has_residual != 0 ? residual[c] : 0.0f);
    out[c] = p.round_output != 0 ? round_bf16(result) : result;
}

// ---------------------------------------------------------------------------------------
// Batched prefill: the short convolution over the rows of a chunk. The convolution of row t
// depends on the inputs of rows t-3..t only (never on earlier outputs), so every (channel,
// token) is an independent thread; rows before the chunk come from `state`, which a second
// dispatch (`conv_state_update`) advances to the last three inputs of the chunk.
// ---------------------------------------------------------------------------------------
struct ConvBatchParams {
    uint channels;
    uint tokens;
    uint has_residual;
    uint round_output;     // 1: the call site wants a BF16 result
    uint in_stride;        // floats between the input rows of consecutive tokens
    uint residual_stride;
    uint out_stride;
};

// Same arithmetic as `short_conv_step`, with the three previous inputs fetched from the chunk
// (or from the state before the first rows of the chunk).
kernel void short_conv_batch(device const ushort* weight [[buffer(0)]],   // BF16 [channels, 4, 1]
                             device const float* x [[buffer(1)]],
                             device const float* state [[buffer(2)]],     // [3, channels]
                             device const float* residual [[buffer(3)]],
                             device float* out [[buffer(4)]],
                             constant ConvBatchParams& p [[buffer(5)]],
                             uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, t = gid.y;
    if (c >= p.channels || t >= p.tokens) return;
    const float input = x[t * p.in_stride + c];
    float value = 0.0f;
    for (uint j = 0; j < 3; ++j) {
        const float previous = t + j >= 3 ? x[(t + j - 3) * p.in_stride + c] : state[(t + j) * p.channels + c];
        value += previous * from_bf16_bits(weight[c * 4 + j]);
    }
    value += input * from_bf16_bits(weight[c * 4 + 3]);
    float result = round_bf16((value + input) / 2.23606797749979f);
    if (p.has_residual != 0) result += residual[t * p.residual_stride + c];
    out[t * p.out_stride + c] = p.round_output != 0 ? round_bf16(result) : result;
}

struct ConvStateParams {
    uint channels;
    uint tokens;
    uint in_stride;
};

// state <- the last three rows of [state; x_0 .. x_{tokens-1}]; one thread per channel.
kernel void conv_state_update(device const float* x [[buffer(0)]],
                              device float* state [[buffer(1)]],
                              constant ConvStateParams& p [[buffer(2)]],
                              uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    const float old[3] = {state[c], state[p.channels + c], state[2 * p.channels + c]};
    for (uint j = 0; j < 3; ++j) {
        const uint index = p.tokens + j;   // position in [state; x]
        state[j * p.channels + c] = index < 3 ? old[index] : x[(index - 3) * p.in_stride + c];
    }
}

// ---------------------------------------------------------------------------------------
// Batched prefill: the message controllers of a chunk (same table as above, so the strides in
// its header are the tokens' row distances). Three dispatches: the normalised pairs, the down
// projections as a GEMM over the tokens (the 64 x 4608 matrix is read once per tile of tokens
// instead of once per token), then the gates as a GEMM with the 2 x 2304 x 64 matrices.
// Activations and weights are BF16 values, exact in half; sums in FP32.
// ---------------------------------------------------------------------------------------

// pair[token, site] = [rms_norm(x) rounded to BF16, rms_norm(message) rounded to BF16], half.
// Grid [sites, tokens], 576 threads: four consecutive values of x and of the message each.
kernel void controller_pair_norm(device const float* x_in [[buffer(0)]],
                                 device const float* message_in [[buffer(1)]],
                                 device half* pair [[buffer(2)]],   // [tokens, sites, 2 * HIDDEN]
                                 constant uint* table [[buffer(3)]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]],
                                 uint simd_group [[simdgroup_index_in_threadgroup]],
                                 uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float sums[2][NORM_THREADS / 32];
    const uint site = group.x, token = group.y;
    constant uint* t = table + CONTROLLER_HEADER_WORDS + site * CONTROLLER_SITE_WORDS;
    device const float4* x = reinterpret_cast<device const float4*>(x_in + token * table[2] + t[0] * HIDDEN);
    device const float4* m = reinterpret_cast<device const float4*>(message_in + token * table[3] + t[1] * HIDDEN);
    const float4 a = x[tid], b = m[tid];
    const float square_a = simd_sum(dot(a, a)), square_b = simd_sum(dot(b, b));
    if (lane == 0) {
        sums[0][simd_group] = square_a;
        sums[1][simd_group] = square_b;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total_a = 0.0f, total_b = 0.0f;
    for (uint g = 0; g < NORM_THREADS / 32; ++g) {
        total_a += sums[0][g];
        total_b += sums[1][g];
    }
    const float eps = as_type<float>(table[0]);
    const float inverse_a = precise::rsqrt(total_a / float(HIDDEN) + eps);
    const float inverse_b = precise::rsqrt(total_b / float(HIDDEN) + eps);
    device half* out = pair + (ulong(token) * table[1] + site) * (2 * HIDDEN);
    const float4 na = a * inverse_a, nb = b * inverse_b;
    *reinterpret_cast<device packed_half4*>(out + tid * 4) =
        packed_half4(half4(round_bf16(na.x), round_bf16(na.y), round_bf16(na.z), round_bf16(na.w)));
    *reinterpret_cast<device packed_half4*>(out + HIDDEN + tid * 4) =
        packed_half4(half4(round_bf16(nb.x), round_bf16(nb.y), round_bf16(nb.z), round_bf16(nb.w)));
}

constant constexpr uint CG_LD = 64 + 8;   // row stride of the half tiles (64 inputs + padding)

// hidden[token, site, r] = round_bf16(sum_k pair[token, site, k] * down[r, k]), K = 2 * HIDDEN.
// Grid [token tiles of 16, sites], 128 threads: SIMD group g owns rows 16 g .. 16 g + 15.
kernel void controller_down_gemm(device const uchar* shard0 [[buffer(0)]],
                                 device const uchar* shard1 [[buffer(1)]],
                                 device const uchar* shard2 [[buffer(2)]],
                                 device const uchar* shard3 [[buffer(3)]],
                                 device const half* pair [[buffer(4)]],
                                 device float* hidden [[buffer(5)]],   // [tokens, sites, 64]
                                 constant uint* table [[buffer(6)]],
                                 uint2 grid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half smem[(16 + 64) * CG_LD];
    threadgroup half* As = smem;
    threadgroup half* Bs = smem + 16 * CG_LD;
    const uint site = grid.y, tokens = table[5], sites = table[1];
    constant uint* t = table + CONTROLLER_HEADER_WORDS + site * CONTROLLER_SITE_WORDS;
    const uint t0 = grid.x * 16;
    device const ushort* down = reinterpret_cast<device const ushort*>(
        pick_shard(t[3], shard0, shard1, shard2, shard3) + join_offset(t[4], t[5]));
    const uint a_row = tid / 8, a_part = tid % 8;            // 16 rows x 8 parts of 8 halves
    const uint a_token = min(t0 + a_row, tokens - 1);
    device const half* a_src = pair + (ulong(a_token) * sites + site) * (2 * HIDDEN) + a_part * 8;
    const uint b_row = tid / 2, b_half = tid % 2;            // 64 rows x 2 halves of 32 inputs
    device const ushort* b_src = down + ulong(b_row) * (2 * HIDDEN) + b_half * 32;

    simdgroup_float8x8 acc[2][2];
    for (uint i = 0; i < 2; ++i)
        for (uint j = 0; j < 2; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kc = 0; kc < 2 * HIDDEN; kc += 64) {
        *reinterpret_cast<threadgroup packed_uint4*>(As + a_row * CG_LD + a_part * 8) =
            *reinterpret_cast<device const packed_uint4*>(a_src + kc);
        threadgroup half* b_dst = Bs + b_row * CG_LD + b_half * 32;
        for (uint i = 0; i < 4; ++i) {
            const uint4 w = uint4(*reinterpret_cast<device const packed_uint4*>(b_src + kc + i * 8));
            for (uint j = 0; j < 4; ++j) {
                b_dst[i * 8 + j * 2] = half(from_bf16_bits(ushort(w[j])));
                b_dst[i * 8 + j * 2 + 1] = half(from_bf16_bits(ushort(w[j] >> 16)));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < 8; ++kk) {
            simdgroup_half8x8 a[2], b[2];
            for (uint i = 0; i < 2; ++i) simdgroup_load(a[i], As + i * 8 * CG_LD + kk * 8, CG_LD);
            for (uint j = 0; j < 2; ++j)
                simdgroup_load(b[j], Bs + (sg * 16 + j * 8) * CG_LD + kk * 8, CG_LD, ulong2(0, 0), true);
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
            device float* dst = hidden + (ulong(token) * sites + site) * GATE_RANK + sg * 16 + j * 8 + coord.x;
            dst[0] = round_bf16(acc[i][j].thread_elements()[0]);
            dst[1] = round_bf16(acc[i][j].thread_elements()[1]);
        }
    }
}

// out = (1 - tanh(forget)) * x + tanh(gain) * message with forget and gain the 64-long dot
// products of the hidden values with the rows of the two [HIDDEN, 64] matrices. Grid [HIDDEN /
// 64 column tiles, token tiles of 32, sites], 128 threads: SIMD group g owns columns 16 g ..
// 16 g + 15 of the tile.
kernel void controller_gate_gemm(device const uchar* shard0 [[buffer(0)]],
                                 device const uchar* shard1 [[buffer(1)]],
                                 device const uchar* shard2 [[buffer(2)]],
                                 device const uchar* shard3 [[buffer(3)]],
                                 device const float* x_in [[buffer(4)]],
                                 device const float* message_in [[buffer(5)]],
                                 device const float* hidden [[buffer(6)]],   // [tokens, sites, 64]
                                 device float* out_in [[buffer(7)]],
                                 constant uint* table [[buffer(8)]],
                                 uint3 grid [[threadgroup_position_in_grid]],
                                 uint tid [[thread_index_in_threadgroup]],
                                 uint sg [[simdgroup_index_in_threadgroup]],
                                 uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half smem[(32 + 2 * 64) * CG_LD];
    threadgroup half* As = smem;
    threadgroup half* Bf = smem + 32 * CG_LD;
    threadgroup half* Bg = Bf + 64 * CG_LD;
    const uint site = grid.z, tokens = table[5], sites = table[1];
    constant uint* t = table + CONTROLLER_HEADER_WORDS + site * CONTROLLER_SITE_WORDS;
    const uint n0 = grid.x * 64, t0 = grid.y * 32;
    device const uchar* shard = pick_shard(t[3], shard0, shard1, shard2, shard3);
    device const ushort* forget = reinterpret_cast<device const ushort*>(shard + join_offset(t[6], t[7]));
    device const ushort* gain = reinterpret_cast<device const ushort*>(shard + join_offset(t[8], t[9]));

    // hidden values of the 32 tokens (rows of 64), as half: 2 threads per row... 128 threads x 16
    {
        const uint row = tid / 4, part = tid % 4;
        const uint token = min(t0 + row, tokens - 1);
        device const float4* src = reinterpret_cast<device const float4*>(
            hidden + (ulong(token) * sites + site) * GATE_RANK + part * 16);
        for (uint i = 0; i < 4; ++i) {
            const float4 v = src[i];
            threadgroup half* dst = As + row * CG_LD + part * 16 + i * 4;
            dst[0] = half(v.x); dst[1] = half(v.y); dst[2] = half(v.z); dst[3] = half(v.w);
        }
    }
    // the 64 rows (output columns) of both matrices, 64 inputs each: 2 threads per row and matrix
    {
        const bool is_gain = tid >= 64;
        const uint row = (tid % 64);
        device const ushort* src = (is_gain ? gain : forget) + ulong(n0 + row) * GATE_RANK;
        threadgroup half* dst = (is_gain ? Bg : Bf) + row * CG_LD;
        for (uint i = 0; i < 8; ++i) {
            const uint4 w = uint4(*reinterpret_cast<device const packed_uint4*>(src + i * 8));
            for (uint j = 0; j < 4; ++j) {
                dst[i * 8 + j * 2] = half(from_bf16_bits(ushort(w[j])));
                dst[i * 8 + j * 2 + 1] = half(from_bf16_bits(ushort(w[j] >> 16)));
            }
        }
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    simdgroup_float8x8 acc_f[4][2], acc_g[4][2];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 2; ++j) {
            acc_f[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            acc_g[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
        }
    for (uint kk = 0; kk < 8; ++kk) {
        simdgroup_half8x8 a[4], bf[2], bg[2];
        for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], As + i * 8 * CG_LD + kk * 8, CG_LD);
        for (uint j = 0; j < 2; ++j) {
            simdgroup_load(bf[j], Bf + (sg * 16 + j * 8) * CG_LD + kk * 8, CG_LD, ulong2(0, 0), true);
            simdgroup_load(bg[j], Bg + (sg * 16 + j * 8) * CG_LD + kk * 8, CG_LD, ulong2(0, 0), true);
        }
        for (uint i = 0; i < 4; ++i)
            for (uint j = 0; j < 2; ++j) {
                simdgroup_multiply_accumulate(acc_f[i][j], a[i], bf[j], acc_f[i][j]);
                simdgroup_multiply_accumulate(acc_g[i][j], a[i], bg[j], acc_g[i][j]);
            }
    }
    const short2 coord = fragment_coord(ushort(lane));
    for (uint i = 0; i < 4; ++i) {
        const uint token = t0 + i * 8 + coord.y;
        if (token >= tokens) continue;
        device const float* x = x_in + ulong(token) * table[2] + t[0] * HIDDEN;
        device const float* message = message_in + ulong(token) * table[3] + t[1] * HIDDEN;
        device float* out = out_in + ulong(token) * table[4] + t[2] * HIDDEN;
        for (uint j = 0; j < 2; ++j) {
            const uint column = n0 + sg * 16 + j * 8 + coord.x;
            for (uint e = 0; e < 2; ++e) {
                const float forget_sum = acc_f[i][j].thread_elements()[e];
                const float gain_sum = acc_g[i][j].thread_elements()[e];
                // fast::tanh: absolute error <= 2.4e-7 against precise::tanh (measured on 1e6 values
                // from 1e-6 to 12), far below the FP32 sums feeding it; costs a quarter.
                out[column + e] = product(1.0f - fast::tanh(forget_sum), x[column + e])
                                + product(fast::tanh(gain_sum), message[column + e]);
            }
        }
    }
}
