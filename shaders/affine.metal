// 4-bit affine quantised (group 64, BF16 scale and bias) matrix-vector products (plain, with a
// fused short-convolution epilogue, several matrices in one dispatch, soft-capped logits), the
// embedding lookup, the arg-max and the batched prefill GEMM. MLX layout: a row of K inputs is K/8 u32 words, least
// significant nibble first; `scales` and `biases` are [rows, K/64] BF16 (stored as ushort).
// weight = scale * code + bias, so a group contributes  scale * sum(x * code) + bias * sum(x).

// The host prepends `#define AFFINE_BITS n` (3 to 8; 4 when absent) to specialise every kernel
// of this file for the code width of the checkpoint's matrices (D-025: the oQ3e checkpoint
// stores projections and the embedding as 8-bit and the unembedding as 6-bit). Width 4 keeps
// the original nibble code below, untouched; any other width reads a little-endian bit
// stream: a row of K inputs is K * AFFINE_BITS / 8 bytes, value i at bit i * AFFINE_BITS.
#ifndef AFFINE_BITS
#define AFFINE_BITS 4
#endif

#if AFFINE_BITS != 4
// Value `i` of a packed row of `AFFINE_BITS`-bit codes. Rows start 4-byte aligned.
inline uint affine_code(device const uchar* row, uint i) {
    const uint bit = i * AFFINE_BITS;
    const uint byte = bit >> 3, shift = bit & 7u;
    uint v = uint(row[byte]);
    if (shift + AFFINE_BITS > 8u) v |= uint(row[byte + 1]) << 8;
    return (v >> shift) & ((1u << AFFINE_BITS) - 1u);
}
#endif

constant constexpr uint AFFINE_SIMDGROUPS = 4;
constant constexpr uint AFFINE_ROWS_PER_SIMDGROUP = 2;
constant constexpr uint AFFINE_ROWS_PER_GROUP = AFFINE_SIMDGROUPS * AFFINE_ROWS_PER_SIMDGROUP;
constant constexpr uint AFFINE_GROUP_SIZE = 64;
constant constexpr uint AFFINE_LANE_VALUES = 8;                 // one u32 word per lane
constant constexpr uint AFFINE_BLOCK = 32 * AFFINE_LANE_VALUES; // inputs per simd-group step

// The unembedding is one large dispatch and prefers fewer, longer rows per simd group (measured:
// 986 against 1169 us for the layout of the projections): 2 simd groups x 8 rows.
constant constexpr uint UNEMBED_ROWS_PER_SIMDGROUP = 8;
constant constexpr uint UNEMBED_ROWS_PER_GROUP = 2 * UNEMBED_ROWS_PER_SIMDGROUP;

struct AffineParams {
    uint n;       // output rows to compute
    uint k;       // inputs, a multiple of 64
    uint cap_bits; // soft-cap as FP32 bits (softcap kernel only)
};

// Dot products of `x` with rows row0..row0+ROWS-1 of one quantised matrix (ROWS is 2 for the
// projections, 8 for the unembedding), FP32 accumulation, summed over the simd group; every lane
// returns the totals. Rows >= n repeat row n-1 (the caller skips their stores), which keeps every
// lane convergent for `simd_sum`. The matrix-vector kernels below are built on it.
// `round_input` rounds x to BF16 first.
//
// The order of the additions follows MLX's `qmv` (VPT = 8 values per lane and block) and
// `qmv_fast` (VPT = 16, which MLX picks when K is a multiple of 512): the sum of x over a
// lane's values in groups of four, the products of a nibble group of four added left to
// right and then to the lane's running dot, and scale and bias applied per block. Rounding
// to BF16 afterwards makes a different order visible only as the occasional flipped element,
// and a flipped element changes everything downstream, so the order is kept identical.
template <bool round_input, uint VPT, uint ROWS>
inline void affine_rows(device const uint* w, device const ushort* scales,
                        device const ushort* biases, device const float* x, uint n, uint k,
                        uint row0, uint lane, thread float* total) {
    const uint words = k / 8, groups = k / AFFINE_GROUP_SIZE;
#if AFFINE_BITS != 4
    const uint row_bytes = k * AFFINE_BITS / 8;
    device const uchar* wb = reinterpret_cast<device const uchar*>(w);
#endif
    float acc[ROWS] = {};
    for (uint col = lane * VPT; col < k; col += 32 * VPT) {
        float xv[VPT];
        float xsum = 0.0f;
        #pragma unroll
        for (uint i = 0; i < VPT; i += 4) {
            #pragma unroll
            for (uint j = 0; j < 4; ++j) {
                xv[i + j] = round_input ? round_bf16(x[col + i + j]) : x[col + i + j];
            }
            xsum += xv[i] + xv[i + 1] + xv[i + 2] + xv[i + 3];
        }
        const uint group = col / AFFINE_GROUP_SIZE;
        #pragma unroll
        for (uint r = 0; r < ROWS; ++r) {
            const uint row = min(row0 + r, n - 1);
            float dot = 0.0f;
#if AFFINE_BITS == 4
            #pragma unroll
            for (uint word = 0; word < VPT / 8; ++word) {
                const uint packed = w[row * words + col / 8 + word];
                #pragma unroll
                for (uint i = 0; i < 8; i += 4) {
                    const uint v = word * 8 + i;
                    dot += (xv[v] * float((packed >> (4 * i)) & 0xFu)
                            + xv[v + 1] * float((packed >> (4 * i + 4)) & 0xFu)
                            + xv[v + 2] * float((packed >> (4 * i + 8)) & 0xFu)
                            + xv[v + 3] * float((packed >> (4 * i + 12)) & 0xFu));
                }
            }
#else
            // Same grouping of the additions as the nibble code: four products, then the sum.
            // The lane's VPT codes are loaded once, as 32-bit words (8-bit codes: the block
            // starts 4-byte aligned) or as 16-bit pieces (6-bit codes: 6 bytes per 8 values),
            // then taken apart in registers.
            device const uchar* wr = wb + ulong(row) * row_bytes + col * AFFINE_BITS / 8;
#if AFFINE_BITS == 8
            uint block[VPT / 4];
            #pragma unroll
            for (uint i = 0; i < VPT / 4; ++i) block[i] = reinterpret_cast<device const uint*>(wr)[i];
            #pragma unroll
            for (uint v = 0; v < VPT; v += 4) {
                const uint packed = block[v / 4];
                dot += (xv[v] * float(packed & 0xFFu)
                        + xv[v + 1] * float((packed >> 8) & 0xFFu)
                        + xv[v + 2] * float((packed >> 16) & 0xFFu)
                        + xv[v + 3] * float(packed >> 24));
            }
#else
            constexpr uint PIECES = VPT * AFFINE_BITS / 16;
            ushort block[PIECES + 1];
            #pragma unroll
            for (uint i = 0; i < PIECES; ++i) block[i] = reinterpret_cast<device const ushort*>(wr)[i];
            block[PIECES] = 0;
            #pragma unroll
            for (uint v = 0; v < VPT; v += 4) {
                float c[4];
                #pragma unroll
                for (uint u = 0; u < 4; ++u) {
                    const uint bit = (v + u) * AFFINE_BITS, k = bit >> 4;
                    c[u] = float(((uint(block[k]) | (uint(block[k + 1]) << 16)) >> (bit & 15u))
                                 & ((1u << AFFINE_BITS) - 1u));
                }
                dot += (xv[v] * c[0] + xv[v + 1] * c[1] + xv[v + 2] * c[2] + xv[v + 3] * c[3]);
            }
#endif
#endif
            acc[r] += from_bf16_bits(scales[row * groups + group]) * dot
                    + xsum * from_bf16_bits(biases[row * groups + group]);
        }
    }
    #pragma unroll
    for (uint r = 0; r < ROWS; ++r) total[r] = simd_sum(acc[r]);
}

// y = round_bf16(W x): the reference's projections return BF16. VPT is 8 or 16 values per
// lane and block (see `affine_rows`); the host picks 16 when K is a multiple of 512.
template <uint VPT>
kernel void affine_matvec_bf16(device const uint* w [[buffer(0)]],
                               device const ushort* scales [[buffer(1)]],
                               device const ushort* biases [[buffer(2)]],
                               device const float* x [[buffer(3)]],
                               device float* y [[buffer(4)]],
                               constant AffineParams& p [[buffer(5)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = group * AFFINE_ROWS_PER_GROUP + simdgroup * AFFINE_ROWS_PER_SIMDGROUP;
    if (row0 >= p.n) return;
    float total[AFFINE_ROWS_PER_SIMDGROUP];
    affine_rows<false, VPT, AFFINE_ROWS_PER_SIMDGROUP>(w, scales, biases, x, p.n, p.k, row0, lane, total);
    if (lane == 0) {
        #pragma unroll
        for (uint r = 0; r < AFFINE_ROWS_PER_SIMDGROUP; ++r)
            if (row0 + r < p.n) y[row0 + r] = round_bf16(total[r]);
    }
}
template [[host_name("affine_matvec_bf16")]] kernel decltype(affine_matvec_bf16<8>) affine_matvec_bf16<8>;
template [[host_name("affine_matvec_bf16_fast")]] kernel decltype(affine_matvec_bf16<16>) affine_matvec_bf16<16>;

// y = round_bf16(W x) like `affine_matvec_bf16`, then the layer's short convolution (see
// `short_conv_step`) over the result as the epilogue of the same dispatch: `conv_out` is the
// convolution (plus `residual` when `p.cap_bits` is 1) in FP32 and `conv_state` [3, n] is
// advanced in place. The output row is the channel.
kernel void affine_matvec_conv(device const uint* w [[buffer(0)]],
                               device const ushort* scales [[buffer(1)]],
                               device const ushort* biases [[buffer(2)]],
                               device const float* x [[buffer(3)]],
                               device float* y [[buffer(4)]],
                               device const ushort* conv_weight [[buffer(5)]],
                               device float* conv_state [[buffer(6)]],
                               device const float* residual [[buffer(7)]],
                               device float* conv_out [[buffer(8)]],
                               constant AffineParams& p [[buffer(9)]],
                               uint group [[threadgroup_position_in_grid]],
                               uint simdgroup [[simdgroup_index_in_threadgroup]],
                               uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = group * AFFINE_ROWS_PER_GROUP + simdgroup * AFFINE_ROWS_PER_SIMDGROUP;
    if (row0 >= p.n) return;
    float total[AFFINE_ROWS_PER_SIMDGROUP];
    affine_rows<false, 16, AFFINE_ROWS_PER_SIMDGROUP>(w, scales, biases, x, p.n, p.k, row0, lane, total);
    if (lane == 0) {
        #pragma unroll
        for (uint r = 0; r < AFFINE_ROWS_PER_SIMDGROUP; ++r) {
            const uint row = row0 + r;
            if (row >= p.n) continue;
            const float value = round_bf16(total[r]);
            y[row] = value;
            conv_out[row] = short_conv_step(conv_weight, conv_state, p.n, row, value,
                                            p.cap_bits != 0, p.cap_bits != 0 ? residual[row] : 0.0f);
        }
    }
}

// Several matrices that share their input width in one dispatch (the projections of an
// attention layer). The four checkpoint shards are bound whole; a table of u32 describes the
// segments: [segment count, k] then per segment [shard, rows, first threadgroup, input row,
// output offset (floats), weight offset (lo, hi), scales offset (lo, hi), biases offset (lo,
// hi)], all offsets in bytes into the shard. A threadgroup serves 8 rows of one segment.
// A segment may also carry the static k or v convolution of a sliding layer as its epilogue
// (words 11-14: kind 0 none, 1 k, 2 v; shard and byte offset of the BF16 [rows, 4, 1] tap
// weights): `y` receives the projection, `k_out`/`v_out` the convolved row, and `k_state` /
// `v_state` ([3, rows] FP32) advance in place.
constant constexpr uint MULTI_SEGMENT_WORDS = 15;
constant constexpr uint MULTI_MAX_SEGMENTS = 8;   // checked on the host

kernel void affine_multi_bf16(device const uchar* shard0 [[buffer(0)]],
                              device const uchar* shard1 [[buffer(1)]],
                              device const uchar* shard2 [[buffer(2)]],
                              device const uchar* shard3 [[buffer(3)]],
                              device const float* x [[buffer(4)]],
                              device float* y [[buffer(5)]],
                              device float* k_state [[buffer(6)]],
                              device float* v_state [[buffer(7)]],
                              device float* k_out [[buffer(8)]],
                              device float* v_out [[buffer(9)]],
                              constant uint* table [[buffer(10)]],
                              uint group [[threadgroup_position_in_grid]],
                              uint simdgroup [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    const uint count = table[0], k = table[1];
    // Unrolled with every table load independent of the others: the loop over `count` waited for each
    // load in turn (5 us of a 51 us visit, measured in the probe).
    uint seg = 0;
    #pragma unroll
    for (uint i = 1; i < MULTI_MAX_SEGMENTS; ++i) {
        if (i < count && group >= table[2 + i * MULTI_SEGMENT_WORDS + 2]) seg = i;
    }
    constant uint* t = table + 2 + seg * MULTI_SEGMENT_WORDS;
    const uint rows = t[1];
    const uint row0 = (group - t[2]) * AFFINE_ROWS_PER_GROUP + simdgroup * AFFINE_ROWS_PER_SIMDGROUP;
    if (row0 >= rows) return;
    device const uchar* shard = t[0] == 0 ? shard0 : t[0] == 1 ? shard1 : t[0] == 2 ? shard2 : shard3;
    device const uint* w = reinterpret_cast<device const uint*>(shard + (ulong(t[6]) << 32 | t[5]));
    device const ushort* scales = reinterpret_cast<device const ushort*>(shard + (ulong(t[8]) << 32 | t[7]));
    device const ushort* biases = reinterpret_cast<device const ushort*>(shard + (ulong(t[10]) << 32 | t[9]));
    float total[AFFINE_ROWS_PER_SIMDGROUP];
    affine_rows<false, 8, AFFINE_ROWS_PER_SIMDGROUP>(w, scales, biases, x + t[3] * k, rows, k, row0, lane, total);
    if (lane == 0) {
        const uint kind = t[11];
        device const ushort* conv_weight = reinterpret_cast<device const ushort*>(
            pick_shard(t[12], shard0, shard1, shard2, shard3) + join_offset(t[13], t[14]));
        #pragma unroll
        for (uint r = 0; r < AFFINE_ROWS_PER_SIMDGROUP; ++r) {
            const uint row = row0 + r;
            if (row >= rows) continue;
            const float value = round_bf16(total[r]);
            y[t[4] + row] = value;
            if (kind != 0) {
                (kind == 1 ? k_out : v_out)[row] = round_bf16(short_conv_step(
                    conv_weight, kind == 1 ? k_state : v_state, rows, row, value, false, 0.0f));
            }
        }
    }
}

// y = cap * tanh(bf16(x) W / cap), FP32 throughout: `_logits_from_norm` casts the (FP32)
// final-norm output to BF16, then the head returns FP32 logits.
kernel void affine_matvec_softcap(device const uint* w [[buffer(0)]],
                                  device const ushort* scales [[buffer(1)]],
                                  device const ushort* biases [[buffer(2)]],
                                  device const float* x [[buffer(3)]],
                                  device float* y [[buffer(4)]],
                                  constant AffineParams& p [[buffer(5)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint simdgroup [[simdgroup_index_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]]) {
    const uint row0 = group * UNEMBED_ROWS_PER_GROUP + simdgroup * UNEMBED_ROWS_PER_SIMDGROUP;
    if (row0 >= p.n) return;
    const float cap = as_type<float>(p.cap_bits);
    float total[UNEMBED_ROWS_PER_SIMDGROUP];
    affine_rows<true, 8, UNEMBED_ROWS_PER_SIMDGROUP>(w, scales, biases, x, p.n, p.k, row0, lane, total);
    if (lane == 0) {
        #pragma unroll
        for (uint r = 0; r < UNEMBED_ROWS_PER_SIMDGROUP; ++r)
            if (row0 + r < p.n) y[row0 + r] = metal::tanh(total[r] / cap) * cap;
    }
}

constant constexpr uint EMBED_THREADS = 256;
constant constexpr uint EMBED_MAX_K = 4096;

struct EmbedParams {
    uint rows;     // vocabulary rows in the table
    uint k;        // hidden size (<= EMBED_MAX_K)
    uint eps_bits; // RMS-norm epsilon as FP32 bits
    uint out_stride; // floats between the outputs of consecutive tokens (grid y), 0 for one token
};

// out = embed_norm(dequantize(table[token])), one threadgroup. Reference dtype flow (BF16
// throughout, FP32 inside the norm): MLX dequantises as `scale * code + bias` in BF16 arithmetic
// (each operation rounds); `mx.fast.rms_norm` forms `x * rsqrt(mean(x^2) + eps)` in FP32,
// rounds it to BF16, multiplies by the BF16 weight and rounds again. A token outside the
// table yields zeros.
kernel void affine_embed(device const uint* w [[buffer(0)]],
                         device const ushort* scales [[buffer(1)]],
                         device const ushort* biases [[buffer(2)]],
                         device const ushort* norm_weight [[buffer(3)]],
                         device const int* token [[buffer(4)]],
                         device float* out_base [[buffer(5)]],
                         constant EmbedParams& p [[buffer(6)]],
                         uint tid [[thread_index_in_threadgroup]],
                         uint lane [[thread_index_in_simdgroup]],
                         uint simdgroup [[simdgroup_index_in_threadgroup]],
                         uint2 group [[threadgroup_position_in_grid]]) {
    threadgroup float row_values[EMBED_MAX_K];
    threadgroup float partial[EMBED_THREADS / 32];
    device float* out = out_base + group.y * p.out_stride;
    const int id = token[group.y];
    if (id < 0 || uint(id) >= p.rows) {
        for (uint i = tid; i < p.k; i += EMBED_THREADS) out[i] = 0.0f;
        return;
    }
    const uint words = p.k / 8, groups = p.k / AFFINE_GROUP_SIZE;
    float square_sum = 0.0f;
    for (uint i = tid; i < p.k; i += EMBED_THREADS) {
#if AFFINE_BITS == 4
        const uint code = (w[uint(id) * words + i / 8] >> (4 * (i % 8))) & 0xFu;
#else
        const uint code = affine_code(reinterpret_cast<device const uchar*>(w) + ulong(id) * (p.k * AFFINE_BITS / 8), i);
#endif
        const uint g = uint(id) * groups + i / AFFINE_GROUP_SIZE;
        const float v = round_bf16(fma(from_bf16_bits(scales[g]), float(code), from_bf16_bits(biases[g])));
        row_values[i] = v;
        square_sum += v * v;
    }
    square_sum = simd_sum(square_sum);
    if (lane == 0) partial[simdgroup] = square_sum;
    threadgroup_barrier(mem_flags::mem_threadgroup);
    float total = 0.0f;
    for (uint s = 0; s < EMBED_THREADS / 32; ++s) total += partial[s];
    const float inv = metal::precise::rsqrt(total / float(p.k) + as_type<float>(p.eps_bits));
    for (uint i = tid; i < p.k; i += EMBED_THREADS) {
        const float normed = round_bf16(row_values[i] * inv);
        out[i] = round_bf16(from_bf16_bits(norm_weight[i]) * normed);
    }
}

constant constexpr uint ARGMAX_THREADS = 1024;
constant constexpr uint ARGMAX_GROUPS = 64;

// Two stages (one thread group took 55-75 us for 200 000 values): every one of ARGMAX_GROUPS
// groups scans its strided share of the values (ascending indices per thread, so the lowest
// index wins ties) and leaves its best value and index; `affine_argmax` picks among those.
// Index of the largest value (lowest index on ties; NaN never wins).
kernel void affine_argmax_partial(device const float* values [[buffer(0)]],
                                  device float* partial_value [[buffer(1)]],
                                  device uint* partial_index [[buffer(2)]],
                                  constant uint& n [[buffer(3)]],
                                  uint group [[threadgroup_position_in_grid]],
                                  uint tid [[thread_position_in_threadgroup]],
                                  uint lane [[thread_index_in_simdgroup]],
                                  uint simdgroup [[simdgroup_index_in_threadgroup]]) {
    threadgroup float best_value[ARGMAX_THREADS / 32];
    threadgroup uint best_index[ARGMAX_THREADS / 32];
    float best = -INFINITY;
    uint index = 0xFFFFFFFFu;
    for (uint i = group * ARGMAX_THREADS + tid; i < n; i += ARGMAX_GROUPS * ARGMAX_THREADS) {
        const float v = values[i];
        if (v > best) {
            best = v;
            index = i;
        }
    }
    const float group_best = simd_max(best);
    const uint group_index = simd_min(best == group_best ? index : 0xFFFFFFFFu);
    if (lane == 0) {
        best_value[simdgroup] = group_best;
        best_index[simdgroup] = group_index;
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (simdgroup == 0) {
        const float v = best_value[lane];
        const uint idx = best_index[lane];
        const float top = simd_max(v);
        const uint top_index = simd_min(v == top ? idx : 0xFFFFFFFFu);
        if (lane == 0) {
            partial_value[group] = top;
            partial_index[group] = top_index;
        }
    }
}

// Stage 2: one SIMD group over the ARGMAX_GROUPS partial results; out[0] = the index (0 when
// every value was NaN or -inf).
kernel void affine_argmax(device const float* partial_value [[buffer(0)]],
                          device const uint* partial_index [[buffer(1)]],
                          device int* out [[buffer(2)]],
                          uint lane [[thread_index_in_simdgroup]]) {
    float v = partial_value[lane];
    uint idx = partial_index[lane];
    const float v2 = partial_value[lane + 32];
    const uint idx2 = partial_index[lane + 32];
    if (v2 > v || (v2 == v && idx2 < idx)) {
        v = v2;
        idx = idx2;
    }
    const float top = simd_max(v);
    const uint top_index = simd_min(v == top ? idx : 0xFFFFFFFFu);
    if (lane == 0) out[0] = top_index == 0xFFFFFFFFu ? 0 : int(top_index);
}

// ---------------------------------------------------------------------------------------
// Batched prefill: quantised GEMM. Y[t, n] = round_bf16(sum_k X[t, k] W[n, k]) for a chunk of
// tokens at once, with the matrices of `affine_multi_bf16`'s segment table (same words; the
// "first threadgroup" word counts tiles of GEMM_TN rows here, the conv words are ignored).
// A threadgroup (4 SIMD groups) computes a GEMM_TM x GEMM_TN tile of Y: per group of 64
// inputs it converts the x tile to half (every value is a BF16, exact in half) and dequantises
// the weight tile `scale * code + bias` to half in threadgroup memory, then multiplies with
// 8x8x8 simdgroup matrices accumulating in FP32. The sum order differs from the matrix-vector
// kernels (SPEC section 4); the rounding point (BF16 of the FP32 sum) is the same.
// ---------------------------------------------------------------------------------------
constant constexpr uint GEMM_TM = 64;
constant constexpr uint GEMM_TN = 64;
constant constexpr uint GEMM_TK = 64;                   // one quantisation group
constant constexpr uint GEMM_LD = GEMM_TK + 8;          // row stride of the half tiles

// `table`: [tokens, x stride, y stride (floats between the rows of consecutive tokens), then the
// words of `affine_multi_bf16`'s table: segment count, k, segments].
constant constexpr uint GEMM_HEADER_WORDS = 3;

kernel void affine_gemm_multi(device const uchar* shard0 [[buffer(0)]],
                              device const uchar* shard1 [[buffer(1)]],
                              device const uchar* shard2 [[buffer(2)]],
                              device const uchar* shard3 [[buffer(3)]],
                              device const float* x [[buffer(4)]],
                              device float* y [[buffer(5)]],
                              constant uint* table [[buffer(6)]],
                              uint2 tile [[threadgroup_position_in_grid]],
                              uint tid [[thread_index_in_threadgroup]],
                              uint sg [[simdgroup_index_in_threadgroup]],
                              uint lane [[thread_index_in_simdgroup]]) {
    threadgroup half smem[(GEMM_TM + GEMM_TN) * GEMM_LD];
    threadgroup half* As = smem;
    threadgroup half* Bs = smem + GEMM_TM * GEMM_LD;
    const uint tokens = table[0], x_stride = table[1], y_stride = table[2];
    const uint count = table[GEMM_HEADER_WORDS], k = table[GEMM_HEADER_WORDS + 1];
    uint seg = 0;
    for (uint i = 1; i < count; ++i) {
        if (tile.x >= table[GEMM_HEADER_WORDS + 2 + i * MULTI_SEGMENT_WORDS + 2]) seg = i;
    }
    constant uint* t = table + GEMM_HEADER_WORDS + 2 + seg * MULTI_SEGMENT_WORDS;
    const uint rows = t[1];
    const uint n0 = (tile.x - t[2]) * GEMM_TN;
    const uint t0 = tile.y * GEMM_TM;
    device const uchar* shard = pick_shard(t[0], shard0, shard1, shard2, shard3);
    device const uint* w = reinterpret_cast<device const uint*>(shard + join_offset(t[5], t[6]));
    device const ushort* scales = reinterpret_cast<device const ushort*>(shard + join_offset(t[7], t[8]));
    device const ushort* biases = reinterpret_cast<device const ushort*>(shard + join_offset(t[9], t[10]));
    const uint words = k / 8, groups = k / AFFINE_GROUP_SIZE;

    const uint load_row = tid / 2, load_half = tid % 2;   // 64 rows x 2 halves of 32 inputs
    const uint token = t0 + load_row;
    device const float* x_row = x + ulong(min(token, tokens - 1)) * x_stride + t[3] * k;
    const uint weight_row = min(n0 + load_row, rows - 1);
    const uint sy = sg / 2, sx = sg % 2;

    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    for (uint kc = 0; kc < k; kc += GEMM_TK) {
        // x tile
        threadgroup half* a_dst = As + load_row * GEMM_LD + load_half * 32;
        if (token < tokens) {
            device const float4* src = reinterpret_cast<device const float4*>(x_row + kc + load_half * 32);
            for (uint i = 0; i < 8; ++i) {
                const float4 v = src[i];
                a_dst[i * 4] = half(v.x);
                a_dst[i * 4 + 1] = half(v.y);
                a_dst[i * 4 + 2] = half(v.z);
                a_dst[i * 4 + 3] = half(v.w);
            }
        } else {
            for (uint i = 0; i < 32; ++i) a_dst[i] = half(0.0f);
        }
        // weight tile
        {
            const float scale = from_bf16_bits(scales[weight_row * groups + kc / AFFINE_GROUP_SIZE]);
            const float bias = from_bf16_bits(biases[weight_row * groups + kc / AFFINE_GROUP_SIZE]);
            threadgroup half* b_dst = Bs + load_row * GEMM_LD + load_half * 32;
#if AFFINE_BITS == 4
            const uint4 packed = uint4(*reinterpret_cast<device const packed_uint4*>(
                w + weight_row * words + kc / 8 + load_half * 4));
            for (uint word = 0; word < 4; ++word) {
                for (uint i = 0; i < 8; ++i)
                    b_dst[word * 8 + i] = half(fma(scale, float((packed[word] >> (4 * i)) & 0xFu), bias));
            }
#else
            device const uchar* wr = reinterpret_cast<device const uchar*>(w) + ulong(weight_row) * (k * AFFINE_BITS / 8);
            for (uint i = 0; i < 32; ++i)
                b_dst[i] = half(fma(scale, float(affine_code(wr, kc + load_half * 32 + i)), bias));
#endif
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
        for (uint kk = 0; kk < GEMM_TK / 8; ++kk) {
            simdgroup_half8x8 a[4], b[4];
            for (uint i = 0; i < 4; ++i)
                simdgroup_load(a[i], As + (sy * 32 + i * 8) * GEMM_LD + kk * 8, GEMM_LD);
            for (uint j = 0; j < 4; ++j)
                simdgroup_load(b[j], Bs + (sx * 32 + j * 8) * GEMM_LD + kk * 8, GEMM_LD, ulong2(0, 0), true);
            for (uint i = 0; i < 4; ++i)
                for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    // The tiles are free now: every SIMD group stages its 32 x 32 block as FP32.
    threadgroup float* stage = reinterpret_cast<threadgroup float*>(smem) + sg * 1024;
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j) simdgroup_store(acc[i][j], stage + i * 8 * 32 + j * 8, 32);
    simdgroup_barrier(mem_flags::mem_threadgroup);
    const uint n = n0 + sx * 32 + lane;
    if (n < rows) {
        for (uint r = 0; r < 32; ++r) {
            const uint token_out = t0 + sy * 32 + r;
            if (token_out < tokens) y[ulong(token_out) * y_stride + t[4] + n] = round_bf16(stage[r * 32 + lane]);
        }
    }
}
