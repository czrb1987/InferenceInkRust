// Attention core: head preparation, K/V append, scaled dot-product attention with the banded
// relative-position mask and a sink, output gate. Reference: mlx_vlm inkling2 `Attention`,
// `prepare_attention_heads`, inkling `banded_additive_mask`. The first kernel (`attention`) is
// the decode path, one query token; the kernels for a chunk of tokens (batched prefill) follow
// it.
//
// One kernel, one 1024-thread threadgroup per query head. Four SIMD groups first prepare the
// head's inputs (q, the shared k and v head, r) into threadgroup memory, then the current
// token's k and v row is written to the cache; the 32 SIMD groups then run the attention over
// the cache like over any other rows. The three query heads that share a KV head each prepare
// and write the same row (identical bytes, so the race is benign): a threadgroup cannot wait
// for another, and reading the current row from threadgroup memory instead of the cache made
// the main loop four times slower (measured: the compiler stopped overlapping the K/V loads).

constant constexpr uint HEADS = 24;
constant constexpr uint KV_HEADS = 8;
constant constexpr uint HEAD_DIM = 128;
constant constexpr uint D_REL = 16;
constant constexpr uint GROUP = HEADS / KV_HEADS;
constant constexpr uint MAX_SIMDGROUPS = 32;

struct CoreParams {
    uint position;     // tokens already in the sequence; the log scaling uses position + 1
    uint use_tau;      // global layers only
    uint log_floor;
    float log_alpha;
    float qk_clip;
    float rel_clip;
    float eps;
    uint first_row;    // first cache row that may be visible
    uint row_count;    // rows first_row .. first_row + row_count - 1; the last is the query's
    uint window;       // sliding window (0 = global)
    uint rel_extent;   // columns of rel_proj
    float scale;
    uint append_row;   // cache row of the current token (the last visible row)
    uint splits;       // `attention_core_split`: threadgroups per head
};

// One head's additive mask, rel . rel_proj[:, dist] summed sequentially in FP32 and rounded to
// BF16 (the reference mask is a BF16 tensor), for the backward distances 0 .. count - 1
// (count <= rel_extent <= MASK_MAX; zero beyond the band), into threadgroup memory, one distance
// per thread. Computed once per head and step: before, every key recomputed it on all 32 lanes
// of its SIMD group, 16 loads and 16 FMAs against the 4 FMAs of the dot product itself.
constant constexpr uint MASK_MAX = 1024;
inline void fill_band_masks(uint tid, uint threads, const threadgroup float* r_prep,
                            device const ushort* proj, uint rel_extent, uint count,
                            threadgroup float* masks) {
    for (uint dist = tid; dist < count; dist += threads) {
        float acc = 0.0f;
        for (uint d = 0; d < D_REL; ++d) acc += r_prep[d] * from_bf16_bits(proj[d * rel_extent + dist]);
        masks[dist] = round_bf16(acc);
    }
}

// Prepared q (L2 clip of q * q_scale, log scaling), k (clip), v (RMS norm without gamma) and r
// (clip of r * rel_scale, log scaling), rounded to BF16 where the reference rounds. A head's
// squares are summed four per lane and then across the SIMD group (relative heads:
// sequentially).
inline void prepare_head(uint sg, uint lane, uint head, uint kv_head, float tau,
                         device const float* q, device const float* k, device const float* v,
                         device const float* r, device const ushort* q_scale,
                         device const ushort* rel_scale, uint use_tau, float qk_clip,
                         float rel_clip, float eps, threadgroup float* q_prep, threadgroup float* k_prep,
                         threadgroup float* v_prep, threadgroup float* r_prep) {
    if (sg == 3) {
        if (lane >= D_REL) return;
        const uint base = head * D_REL;
        float sum = 0, own = 0;
        for (uint i = 0; i < D_REL; ++i) {
            float x = r[base + i] * from_bf16_bits(rel_scale[base + i]);
            sum += x * x;
            if (i == lane) own = x;
        }
        const float ratio = rel_clip / (precise::sqrt(sum) + 1e-6f);
        float y = round_bf16(own * (ratio > 1.0f ? 1.0f : ratio));
        if (use_tau != 0) y = round_bf16(y * tau);
        r_prep[lane] = y;
        return;
    }
    const bool is_q = sg == 0, is_v = sg == 2;
    const uint offset = (is_q ? head : kv_head) * HEAD_DIM + lane * 4;
    device const float* input = is_q ? q : (is_v ? v : k);
    threadgroup float* output = is_q ? q_prep : (is_v ? v_prep : k_prep);
    // One 16-byte load of the four inputs (and one 8-byte load of the four scales) per lane; the offsets
    // are multiples of four elements.
    const float4 loaded = *reinterpret_cast<device const float4*>(input + offset);
    // `packed_ushort4`: q_scale is a checkpoint tensor, which is only 4-byte aligned (an `ushort4`
    // load needs 8).
    const ushort4 scales = is_q ? ushort4(*reinterpret_cast<device const packed_ushort4*>(q_scale + offset)) : ushort4(0);
    float xs[4], sum = 0;
    for (uint i = 0; i < 4; ++i) {
        xs[i] = loaded[i];
        if (is_q) xs[i] *= from_bf16_bits(scales[i]);
        sum += xs[i] * xs[i];
    }
    sum = simd_sum(sum);
    float factor;
    if (is_v) {
        factor = precise::rsqrt(sum / 128.0f + eps);
    } else {
        const float ratio = qk_clip / (precise::sqrt(sum) + 1e-6f);
        factor = ratio > 1.0f ? 1.0f : ratio;
    }
    for (uint i = 0; i < 4; ++i) {
        float y = round_bf16(xs[i] * factor);
        if (is_q && use_tau != 0) y = round_bf16(y * tau);
        output[lane * 4 + i] = y;
    }
}

// softmax(scale * q.k + mask) . v with a zero key/value row carrying the sink logit, laid out
// like MLX's `sdpa_vector` (the kernel the reference runs for one query), operation for
// operation, so that BF16 roundings of the result agree with the reference: 32 SIMD groups,
// group g walks the keys g, g + 32, ... with an online softmax (one key per step, 4 dimensions
// per lane, `fast::exp`), then the groups are merged through threadgroup memory. The sink is
// the last key of the sequence: zero key, zero value, its logit in place of the mask.
// Keys at backward distance >= window never enter the sequence (the reference cache drops
// them). Query head h reads KV head h / 3. The result is rounded to BF16, then multiplied by
// the sigmoid of the gate (written as MLX's `Sigmoid` op computes it: exp of the magnitude,
// then 1 - y for positive inputs) and rounded again.
// The attention proper of one query head (`head`) over the cache rows first_row ..
// first_row + row_count - 1, the last of which is the query's own: see the description below.
// `q_prep` and `r_prep` are the prepared q head and relative head in threadgroup memory,
// `sinks`, `gate`, `attended` and `gated` are indexed like the decode kernel's. Shared by the
// decode kernel and the batched prefill kernel, so both do the same arithmetic.
inline void attend_head(uint head, uint sg, uint lane, uint kv_head, float scale,
                        const threadgroup float* q_prep, const threadgroup float* r_prep,
                        device const float* sinks, device const float* gate,
                        device const ushort* proj, device const ushort* keys,
                        device const ushort* values, device float* attended,
                        device float* gated, uint first_row, uint row_count, uint window,
                        uint rel_extent, const threadgroup float* masks, threadgroup float* outputs,
                        threadgroup float* max_scores, threadgroup float* sum_exp_scores) {
    constexpr uint BN = MAX_SIMDGROUPS;
    float qv[4];
    for (uint i = 0; i < 4; ++i) qv[i] = scale * q_prep[lane * 4 + i];

    const uint last = first_row + row_count - 1;
    uint lo = first_row;
    if (window > 0 && row_count > window) lo = last + 1 - window;
    const uint visible = last + 1 - lo;
    const uint total = visible + 1;     // plus the sink

    float max_score = -3.4028234663852886e38f;   // Limits<float>::finite_min
    float sum_exp_score = 0;
    float o[4] = {0, 0, 0, 0};
    for (uint i = sg; i < total; i += BN) {
        float score = 0;
        float mask;
        float value[4] = {0, 0, 0, 0};
        if (i < visible) {
            const uint row = lo + i;
            const uint base = (row * KV_HEADS + kv_head) * HEAD_DIM + lane * 4;
            const ushort4 kb = *reinterpret_cast<device const ushort4*>(keys + base);
            const ushort4 vb = *reinterpret_cast<device const ushort4*>(values + base);
            const float kf[4] = {from_bf16_bits(kb.x), from_bf16_bits(kb.y), from_bf16_bits(kb.z),
                                 from_bf16_bits(kb.w)};
            value[0] = from_bf16_bits(vb.x);
            value[1] = from_bf16_bits(vb.y);
            value[2] = from_bf16_bits(vb.z);
            value[3] = from_bf16_bits(vb.w);
            score += qv[0] * kf[0];
            score += qv[1] * kf[1];
            score += qv[2] * kf[2];
            score += qv[3] * kf[3];
            const uint dist = last - row;
            mask = dist < rel_extent ? masks[dist] : 0.0f;
        } else {
            mask = sinks[head];
        }
        score = simd_sum(score);
        score += mask;
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (uint j = 0; j < 4; ++j) o[j] = o[j] * factor + exp_score * value[j];
    }

    // The merge: every SIMD group's running state and its four output sums go to threadgroup
    // memory behind one barrier (the values and the order of the sums are those of the
    // one-dimension-at-a-time merge, which needed two barriers per dimension).
    if (lane == 0) {
        max_scores[sg] = max_score;
        sum_exp_scores[sg] = sum_exp_score;
    }
    for (uint j = 0; j < 4; ++j) outputs[j * (BN * 32) + lane * 32 + sg] = o[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_score = max_scores[lane];
    const float new_max = simd_max(max_score);
    const float factor = fast::exp(max_score - new_max);
    sum_exp_score = simd_sum(sum_exp_scores[lane] * factor);
    for (uint j = 0; j < 4; ++j) {
        float merged = simd_sum(outputs[j * (BN * 32) + sg * 32 + lane] * factor);
        merged = sum_exp_score == 0 ? merged : merged / sum_exp_score;
        if (lane == 0) {
            const uint at = head * HEAD_DIM + sg * 4 + j;
            const float attention = round_bf16(merged);
            const float g = gate[at];
            const float y = 1.0f / (1.0f + precise::exp(abs(g)));
            attended[at] = attention;
            gated[at] = round_bf16(attention * (g < 0 ? y : 1.0f - y));
        }
    }
}

[[kernel, max_total_threads_per_threadgroup(1024)]]
void attention_core(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* r [[buffer(3)]],
    device const float* sinks [[buffer(4)]],
    device const float* gate [[buffer(5)]],
    device const ushort* q_scale [[buffer(6)]],
    device const ushort* rel_scale [[buffer(7)]],
    device const ushort* proj [[buffer(8)]],
    device ushort* keys [[buffer(9)]],
    device ushort* values [[buffer(10)]],
    device float* heads_q [[buffer(11)]],
    device float* heads_k [[buffer(12)]],
    device float* heads_v [[buffer(13)]],
    device float* heads_r [[buffer(14)]],
    device float* attended [[buffer(15)]],
    device float* gated [[buffer(16)]],
    constant CoreParams& p [[buffer(17)]],
    uint head [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BN = MAX_SIMDGROUPS;
    threadgroup float outputs[4 * BN * 32];
    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];
    threadgroup float q_prep[HEAD_DIM], k_prep[HEAD_DIM], v_prep[HEAD_DIM], r_prep[D_REL];
    threadgroup float masks[MASK_MAX];

    const uint kv_head = head / GROUP;
    float tau = 1.0f;
    if (p.use_tau != 0) {
        const float ratio = float(p.position + 1u) / float(p.log_floor);
        tau = 1.0f + p.log_alpha * log(max(ratio, 1.0f));
    }
    if (sg < 4) {
        prepare_head(sg, lane, head, kv_head, tau, q, k, v, r, q_scale, rel_scale, p.use_tau,
                     p.qk_clip, p.rel_clip, p.eps, q_prep, k_prep, v_prep, r_prep);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // Every query head of a KV head writes the same current row (identical bytes) so that all
    // read it back from the cache like any other row; the first one also stores the probes.
    const bool owner = head % GROUP == 0;
    if (sg == 0) {
        for (uint i = 0; i < 4; ++i) heads_q[head * HEAD_DIM + lane * 4 + i] = q_prep[lane * 4 + i];
        if (lane < D_REL) heads_r[head * D_REL + lane] = r_prep[lane];
    } else if (sg == 1 || sg == 2) {
        const bool is_k = sg == 1;
        const uint at = (p.append_row * KV_HEADS + kv_head) * HEAD_DIM + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            const float y = is_k ? k_prep[lane * 4 + i] : v_prep[lane * 4 + i];
            (is_k ? keys : values)[at + i] = to_bf16_bits(y);
            if (owner) (is_k ? heads_k : heads_v)[kv_head * HEAD_DIM + lane * 4 + i] = y;
        }
    }
    fill_band_masks(sg * 32 + lane, BN * 32, r_prep, proj, p.rel_extent, min(p.row_count, p.rel_extent),
                    masks);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    attend_head(head, sg, lane, kv_head, p.scale, q_prep, r_prep, sinks, gate, proj, keys, values,
                attended, gated, p.first_row, p.row_count, p.window, p.rel_extent, masks, outputs,
                max_scores, sum_exp_scores);
}

// ---------------------------------------------------------------------------------------
// Decode attention at long context: the keys of a head split across `splits` threadgroups.
// One threadgroup per head runs on one of the GPU's cores (24 groups on 32 cores) with 32 SIMD
// groups that each wait for one K/V row at a time; at 30 000 rows the kernel is bound by that
// latency, not by bytes. `attention_core_split` (grid [24 * splits]) gives threadgroup
// (head, s) a contiguous share of the key indices 0 .. visible (split 0 also takes the sink),
// prepares the head and appends the current row exactly like `attention_core`, and writes its
// partial result (running max, sum, and the output sum scaled to that max, before the division)
// to `partials` [head, split, 130]. `attention_merge` (grid [24], 128 threads) combines the
// partials of a head and applies the output gate. The sums are in a different order than in
// `attention_core` (SPEC section 4).
// ---------------------------------------------------------------------------------------
constant constexpr uint PARTIAL_STRIDE = HEAD_DIM + 2;

[[kernel, max_total_threads_per_threadgroup(1024)]]
void attention_core_split(
    device const float* q [[buffer(0)]],
    device const float* k [[buffer(1)]],
    device const float* v [[buffer(2)]],
    device const float* r [[buffer(3)]],
    device const float* sinks [[buffer(4)]],
    device const float* gate [[buffer(5)]],
    device const ushort* q_scale [[buffer(6)]],
    device const ushort* rel_scale [[buffer(7)]],
    device const ushort* proj [[buffer(8)]],
    device ushort* keys [[buffer(9)]],
    device ushort* values [[buffer(10)]],
    device float* heads_q [[buffer(11)]],
    device float* heads_k [[buffer(12)]],
    device float* heads_v [[buffer(13)]],
    device float* heads_r [[buffer(14)]],
    device float* partials [[buffer(15)]],
    constant CoreParams& p [[buffer(16)]],
    uint group [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BN = MAX_SIMDGROUPS;
    threadgroup float outputs[4 * BN * 32];
    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];
    threadgroup float q_prep[HEAD_DIM], k_prep[HEAD_DIM], v_prep[HEAD_DIM], r_prep[D_REL];
    threadgroup float masks[MASK_MAX];

    const uint head = group % HEADS, split = group / HEADS;
    const uint kv_head = head / GROUP;
    float tau = 1.0f;
    if (p.use_tau != 0) {
        const float ratio = float(p.position + 1u) / float(p.log_floor);
        tau = 1.0f + p.log_alpha * log(max(ratio, 1.0f));
    }
    if (sg < 4) {
        prepare_head(sg, lane, head, kv_head, tau, q, k, v, r, q_scale, rel_scale, p.use_tau,
                     p.qk_clip, p.rel_clip, p.eps, q_prep, k_prep, v_prep, r_prep);
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    // As in `attention_core`: every group writes the same current row (identical bytes) and reads
    // it back like any other row; the first group of the first head of a KV head also stores the probes.
    const bool owner = head % GROUP == 0 && split == 0;
    if (sg == 0) {
        if (split == 0) {
            for (uint i = 0; i < 4; ++i) heads_q[head * HEAD_DIM + lane * 4 + i] = q_prep[lane * 4 + i];
            if (lane < D_REL) heads_r[head * D_REL + lane] = r_prep[lane];
        }
    } else if (sg == 1 || sg == 2) {
        const bool is_k = sg == 1;
        const uint at = (p.append_row * KV_HEADS + kv_head) * HEAD_DIM + lane * 4;
        for (uint i = 0; i < 4; ++i) {
            const float y = is_k ? k_prep[lane * 4 + i] : v_prep[lane * 4 + i];
            (is_k ? keys : values)[at + i] = to_bf16_bits(y);
            if (owner) (is_k ? heads_k : heads_v)[kv_head * HEAD_DIM + lane * 4 + i] = y;
        }
    }
    fill_band_masks(sg * 32 + lane, BN * 32, r_prep, proj, p.rel_extent, min(p.row_count, p.rel_extent),
                    masks);
    threadgroup_barrier(mem_flags::mem_device | mem_flags::mem_threadgroup);

    float qv[4];
    for (uint i = 0; i < 4; ++i) qv[i] = p.scale * q_prep[lane * 4 + i];

    const uint last = p.first_row + p.row_count - 1;
    uint lo = p.first_row;
    if (p.window > 0 && p.row_count > p.window) lo = last + 1 - p.window;
    const uint visible = last + 1 - lo;
    const uint total = visible + 1;     // plus the sink
    const uint share = (total + p.splits - 1) / p.splits;
    const uint begin = min(split * share, total), end = min(begin + share, total);

    float max_score = -3.4028234663852886e38f;
    float sum_exp_score = 0;
    float o[4] = {0, 0, 0, 0};
    for (uint i = begin + sg; i < end; i += BN) {
        float score = 0;
        float mask;
        float value[4] = {0, 0, 0, 0};
        if (i < visible) {
            const uint row = lo + i;
            const uint base = (row * KV_HEADS + kv_head) * HEAD_DIM + lane * 4;
            const ushort4 kb = *reinterpret_cast<device const ushort4*>(keys + base);
            const ushort4 vb = *reinterpret_cast<device const ushort4*>(values + base);
            const float kf[4] = {from_bf16_bits(kb.x), from_bf16_bits(kb.y), from_bf16_bits(kb.z),
                                 from_bf16_bits(kb.w)};
            value[0] = from_bf16_bits(vb.x);
            value[1] = from_bf16_bits(vb.y);
            value[2] = from_bf16_bits(vb.z);
            value[3] = from_bf16_bits(vb.w);
            score += qv[0] * kf[0];
            score += qv[1] * kf[1];
            score += qv[2] * kf[2];
            score += qv[3] * kf[3];
            const uint dist = last - row;
            mask = dist < p.rel_extent ? masks[dist] : 0.0f;
        } else {
            mask = sinks[head];
        }
        score = simd_sum(score);
        score += mask;
        const float new_max = max(max_score, score);
        const float factor = fast::exp(max_score - new_max);
        const float exp_score = fast::exp(score - new_max);
        max_score = new_max;
        sum_exp_score = sum_exp_score * factor + exp_score;
        for (uint j = 0; j < 4; ++j) o[j] = o[j] * factor + exp_score * value[j];
    }

    // One barrier for the merge, as in `attend_head`.
    if (lane == 0) {
        max_scores[sg] = max_score;
        sum_exp_scores[sg] = sum_exp_score;
    }
    for (uint j = 0; j < 4; ++j) outputs[j * (BN * 32) + lane * 32 + sg] = o[j];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    max_score = max_scores[lane];
    const float new_max = simd_max(max_score);
    const float factor = fast::exp(max_score - new_max);
    sum_exp_score = simd_sum(sum_exp_scores[lane] * factor);
    device float* out = partials + (head * p.splits + split) * PARTIAL_STRIDE;
    for (uint j = 0; j < 4; ++j) {
        const float merged = simd_sum(outputs[j * (BN * 32) + sg * 32 + lane] * factor);
        if (lane == 0) out[sg * 4 + j] = merged;
    }
    if (sg == 0 && lane == 0) {
        out[HEAD_DIM] = new_max;
        out[HEAD_DIM + 1] = sum_exp_score;
    }
}

[[kernel, max_total_threads_per_threadgroup(128)]]
void attention_merge(
    device const float* partials [[buffer(0)]],
    device const float* gate [[buffer(1)]],
    device float* attended [[buffer(2)]],
    device float* gated [[buffer(3)]],
    constant CoreParams& p [[buffer(4)]],
    uint head [[threadgroup_position_in_grid]],
    uint tid [[thread_index_in_threadgroup]]) {
    device const float* mine = partials + head * p.splits * PARTIAL_STRIDE;
    float max_score = -3.4028234663852886e38f;
    for (uint s = 0; s < p.splits; ++s) max_score = max(max_score, mine[s * PARTIAL_STRIDE + HEAD_DIM]);
    float sum = 0, merged = 0;
    for (uint s = 0; s < p.splits; ++s) {
        const float factor = fast::exp(mine[s * PARTIAL_STRIDE + HEAD_DIM] - max_score);
        sum += mine[s * PARTIAL_STRIDE + HEAD_DIM + 1] * factor;
        merged += mine[s * PARTIAL_STRIDE + tid] * factor;
    }
    merged = sum == 0 ? merged : merged / sum;
    const uint at = head * HEAD_DIM + tid;
    const float attention = round_bf16(merged);
    const float g = gate[at];
    const float y = 1.0f / (1.0f + precise::exp(abs(g)));
    attended[at] = attention;
    gated[at] = round_bf16(attention * (g < 0 ? y : 1.0f - y));
}

// ---------------------------------------------------------------------------------------
// Batched prefill. `prefill_heads` prepares the heads of every token of the chunk (grid
// [head, token], 128 threads) and appends their K/V rows to the cache (row `append_row + token`,
// written by the first query head of each KV head). Then attention runs: `prefill_attention`
// (grid [head, token], 1024 threads, after the first one has finished for the whole chunk) lets
// every token attend to the rows up to and including its own with the decode kernel's arithmetic
// (the scalar oracle; the production path is the tiled kernel below). The visible rows of token
// t are the (at most `window`) rows ending at row `append_row + t`.
// ---------------------------------------------------------------------------------------
struct PrefillParams {
    uint tokens;
    uint position;       // tokens before the chunk (the log scaling of token t uses position + t + 1)
    uint use_tau;
    uint log_floor;
    float log_alpha;
    float qk_clip;
    float rel_clip;
    float eps;
    uint append_row;     // cache row of the chunk's first token
    uint window;         // sliding window (0 = global)
    uint rel_extent;
    float scale;
    uint proj_stride;    // floats between the projection rows (q, r, gate, sink) of consecutive tokens
    uint kv_stride;      // ... of the convolved k and v rows
};

[[kernel, max_total_threads_per_threadgroup(128)]]
void prefill_heads(
    device const float* q [[buffer(0)]],       // projection rows, q at offset 0 of each
    device const float* r [[buffer(1)]],       // projection rows, r at offset 0 of each
    device const float* k [[buffer(2)]],       // convolved k rows
    device const float* v [[buffer(3)]],
    device const ushort* q_scale [[buffer(4)]],
    device const ushort* rel_scale [[buffer(5)]],
    device ushort* keys [[buffer(6)]],
    device ushort* values [[buffer(7)]],
    device half* heads_q [[buffer(8)]],        // [tokens + 16, 24 * 128], with the log scaling (BF16 values, exact in half)
    device float* heads_r [[buffer(9)]],       // [tokens, 24 * 16]
    constant PrefillParams& p [[buffer(10)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    threadgroup float q_prep[HEAD_DIM], k_prep[HEAD_DIM], v_prep[HEAD_DIM], r_prep[D_REL];
    const uint head = grid.x, t = grid.y;
    const uint kv_head = head / GROUP;
    float tau = 1.0f;
    if (p.use_tau != 0) {
        const float ratio = float(p.position + t + 1u) / float(p.log_floor);
        tau = 1.0f + p.log_alpha * log(max(ratio, 1.0f));
    }
    prepare_head(sg, lane, head, kv_head, tau, q + ulong(t) * p.proj_stride,
                 k + ulong(t) * p.kv_stride, v + ulong(t) * p.kv_stride,
                 r + ulong(t) * p.proj_stride, q_scale, rel_scale, p.use_tau, p.qk_clip,
                 p.rel_clip, p.eps, q_prep, k_prep, v_prep, r_prep);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    if (sg == 0) {
        for (uint i = 0; i < 4; ++i)
            heads_q[ulong(t) * (HEADS * HEAD_DIM) + head * HEAD_DIM + lane * 4 + i] = half(q_prep[lane * 4 + i]);
        if (lane < D_REL) heads_r[ulong(t) * (HEADS * D_REL) + head * D_REL + lane] = r_prep[lane];
    } else if ((sg == 1 || sg == 2) && head % GROUP == 0) {
        const bool is_k = sg == 1;
        const ulong at = (ulong(p.append_row + t) * KV_HEADS + kv_head) * HEAD_DIM + lane * 4;
        for (uint i = 0; i < 4; ++i)
            (is_k ? keys : values)[at + i] = to_bf16_bits(is_k ? k_prep[lane * 4 + i] : v_prep[lane * 4 + i]);
    }
}

[[kernel, max_total_threads_per_threadgroup(1024)]]
void prefill_attention(
    device const half* heads_q [[buffer(0)]],
    device const float* heads_r [[buffer(1)]],
    device const float* sinks [[buffer(2)]],   // projection rows, the sinks at offset 0 of each
    device const float* gate [[buffer(3)]],    // projection rows, the gate at offset 0 of each
    device const ushort* proj [[buffer(4)]],
    device const ushort* keys [[buffer(5)]],
    device const ushort* values [[buffer(6)]],
    device float* attended [[buffer(7)]],      // [tokens, 24 * 128]
    device float* gated [[buffer(8)]],         // [tokens, 24 * 128]
    constant PrefillParams& p [[buffer(9)]],
    uint2 grid [[threadgroup_position_in_grid]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint BN = MAX_SIMDGROUPS;
    threadgroup float outputs[4 * BN * 32];
    threadgroup float max_scores[BN];
    threadgroup float sum_exp_scores[BN];
    threadgroup float q_prep[HEAD_DIM], r_prep[D_REL];
    threadgroup float masks[MASK_MAX];
    const uint head = grid.x, t = grid.y;
    const uint tid = sg * 32 + lane;
    if (tid < HEAD_DIM) q_prep[tid] = float(heads_q[ulong(t) * (HEADS * HEAD_DIM) + head * HEAD_DIM + tid]);
    if (tid < D_REL) r_prep[tid] = heads_r[ulong(t) * (HEADS * D_REL) + head * D_REL + tid];
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint end = p.append_row + t;
    const uint count = p.window > 0 ? min(end + 1, p.window) : end + 1;
    fill_band_masks(tid, BN * 32, r_prep, proj, p.rel_extent, min(count, p.rel_extent), masks);
    threadgroup_barrier(mem_flags::mem_threadgroup);
    attend_head(head, sg, lane, head / GROUP, p.scale, q_prep, r_prep,
                sinks + ulong(t) * p.proj_stride, gate + ulong(t) * p.proj_stride, proj, keys,
                values, attended + ulong(t) * (HEADS * HEAD_DIM),
                gated + ulong(t) * (HEADS * HEAD_DIM), end + 1 - count, count, p.window,
                p.rel_extent, masks, outputs, max_scores, sum_exp_scores);
}

// ---------------------------------------------------------------------------------------
// Batched prefill, tiled attention (the production path; `prefill_attention` above is the
// scalar oracle with the decode kernel's operation order). Two dispatches:
//
// `prefill_rel_mask` forms the BF16 relative-position mask of the chunk once: for every
// (token, head) row the 16-long relative vector times `rel_proj` [16, rel_extent], rounded to
// BF16 (the reference builds this matrix with a matmul as well): rel_mask[row, dist].
//
// `prefill_attention_tiled` is flash attention on 8x8x8 simdgroup matrices (`prefill_attention_tiled_t`
// below, 3 token blocks per threadgroup). A threadgroup is one KV head and 8 * NB consecutive
// tokens; each of its SIMD groups is one query head of one block of 8 tokens, with the 8 query
// rows in registers (the q fragments are loaded once). For every tile of 32 keys, the K and V rows
// are staged as half in threadgroup memory, S = q.k^T comes from the matrix unit, the scale, mask
// and the causal / window limits are applied in the fragment layout, the online softmax (running
// max and sum per row, reduced over the four lanes that hold a row) rescales the output
// accumulators, and P (half) times V is accumulated. The sink starts the running state: its logit
// is the first maximum and its weight 1, its value zero. Rounding as in the decode kernel: the
// attention output is rounded to BF16, multiplied by the sigmoid of the gate and rounded again.
// The sums run in a different order than in the decode kernel (SPEC section 4).
// ---------------------------------------------------------------------------------------
struct RelMaskParams {
    uint rows;         // tokens * heads
    uint cols;         // distances computed (a multiple of 64)
    uint rel_extent;
};

constant constexpr uint RM_LD = 72;   // row stride of the half tiles of the mask GEMM

[[kernel, max_total_threads_per_threadgroup(128)]]
void prefill_rel_mask(device const float* rel [[buffer(0)]],        // [rows, 16]
                      device const ushort* proj [[buffer(1)]],      // BF16 [16, rel_extent]
                      device ushort* mask [[buffer(2)]],            // BF16 bits [rows, cols]
                      constant RelMaskParams& p [[buffer(3)]],
                      uint2 grid [[threadgroup_position_in_grid]],
                      uint tid [[thread_index_in_threadgroup]],
                      uint sg [[simdgroup_index_in_threadgroup]],
                      uint lane [[thread_index_in_simdgroup]]) {
    alignas(16) threadgroup half As[64 * RM_LD];   // [row][16 inputs]
    alignas(16) threadgroup half Bs[16 * RM_LD];   // [input][column]
    const uint c0 = grid.x * 64, r0 = grid.y * 64;
    {
        const uint row = tid / 2, part = tid % 2;
        device const float4* src = reinterpret_cast<device const float4*>(rel + ulong(min(r0 + row, p.rows - 1)) * D_REL + part * 8);
        const float4 a = src[0], b = src[1];
        threadgroup half* dst = As + row * RM_LD + part * 8;
        dst[0] = half(a.x); dst[1] = half(a.y); dst[2] = half(a.z); dst[3] = half(a.w);
        dst[4] = half(b.x); dst[5] = half(b.y); dst[6] = half(b.z); dst[7] = half(b.w);
        // 16 inputs x 64 columns: 8 values per thread
        const uint d = tid / 8, chunk = tid % 8;
        for (uint i = 0; i < 8; ++i)
            Bs[d * RM_LD + chunk * 8 + i] = half(from_bf16_bits(proj[d * p.rel_extent + c0 + chunk * 8 + i]));
    }
    threadgroup_barrier(mem_flags::mem_threadgroup);
    const uint sy = sg / 2, sx = sg % 2;
    simdgroup_float8x8 acc[4][4];
    for (uint i = 0; i < 4; ++i)
        for (uint j = 0; j < 4; ++j) acc[i][j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
    for (uint kk = 0; kk < 2; ++kk) {
        simdgroup_half8x8 a[4], b[4];
        for (uint i = 0; i < 4; ++i) simdgroup_load(a[i], As + (sy * 32 + i * 8) * RM_LD + kk * 8, RM_LD);
        for (uint j = 0; j < 4; ++j) simdgroup_load(b[j], Bs + kk * 8 * RM_LD + sx * 32 + j * 8, RM_LD);
        for (uint i = 0; i < 4; ++i)
            for (uint j = 0; j < 4; ++j) simdgroup_multiply_accumulate(acc[i][j], a[i], b[j], acc[i][j]);
    }
    const short2 coord = fragment_coord(ushort(lane));
    for (uint i = 0; i < 4; ++i) {
        const uint row = r0 + sy * 32 + i * 8 + coord.y;
        if (row >= p.rows) continue;
        for (uint j = 0; j < 4; ++j) {
            const uint col = c0 + sx * 32 + j * 8 + coord.x;
            device ushort* dst = mask + ulong(row) * p.cols + col;
            dst[0] = to_bf16_bits(acc[i][j].thread_elements()[0]);
            dst[1] = to_bf16_bits(acc[i][j].thread_elements()[1]);
        }
    }
}

constant constexpr uint PA_LD = HEAD_DIM + 8;  // row stride of the half K and V tiles

struct TiledParams {
    uint tokens;
    uint append_row;   // cache row of the chunk's first token
    uint window;       // sliding window (0 = global)
    uint rel_cols;     // columns of rel_mask
    float scale;
    uint proj_stride;  // floats between the projection rows (sinks, gate) of consecutive tokens
};

// ---------------------------------------------------------------------------------------
// `prefill_attention_tiled_t` (T803, LOOP 45): the tiled kernel with NB token blocks per
// threadgroup and the rescale of the output on the matrix unit. A threadgroup is one KV head and
// 8 * NB consecutive tokens; its 3 * NB SIMD groups are (token block, query head), one 8-row
// fragment each, as in the kernel above. Per-row arithmetic is that of the kernel above, bit for
// bit: every SIMD group walks its own key tiles (they start at the first key its block can see,
// like the one-block kernel's), so the K/V rows of a step are staged once for all blocks: a step
// stages SPAN = KT + 8 * (NB - 1) rows and block b reads its KT keys at the offset where its
// own tile starts.
//   - Rescaling the output accumulators by `factor` through `thread_elements()` made the compiler
//     treat them as plain registers around the matrix multiplications: with it, P times V cost
//     80 % of the kernel at long context. O <- diag(factor) O on the matrix unit is the same
//     value (one non-zero term per output) and costs nothing measurable.
//   - A tile no row of the SIMD group can see is skipped (the result of running it is no change:
//     scores -inf, factor 1, probabilities 0); a tile at distance >= rel_cols from every row
//     (global layers, long context) takes no mask and no visibility tests.
// ---------------------------------------------------------------------------------------
template <uint NB, uint KT>
[[kernel, max_total_threads_per_threadgroup(NB * 96)]]
void prefill_attention_tiled_t(
    device const half* heads_q [[buffer(0)]],       // [tokens + 16, 24 * 128]
    device const ushort* rel_mask [[buffer(1)]],    // [tokens, 24, rel_cols]
    device const float* sinks [[buffer(2)]],        // projection rows, the sinks at offset 0
    device const float* gate [[buffer(3)]],         // projection rows, the gate at offset 0
    device const ushort* keys [[buffer(4)]],
    device const ushort* values [[buffer(5)]],
    device float* gated [[buffer(6)]],              // [tokens, 24 * 128]
    constant TiledParams& p [[buffer(7)]],
    uint2 grid [[threadgroup_position_in_grid]],    // x: KV head, y: tile of 8 * NB tokens
    uint tid [[thread_index_in_threadgroup]],
    uint sg [[simdgroup_index_in_threadgroup]],
    uint lane [[thread_index_in_simdgroup]]) {
    constexpr uint KF = KT / 8;
    constexpr uint THREADS = NB * 96;
    constexpr uint SPAN = KT + 8 * (NB - 1);
    alignas(16) threadgroup half Ks[SPAN * PA_LD];
    alignas(16) threadgroup half Vs[SPAN * PA_LD];
    const uint kv_head = grid.x, t0 = grid.y * (NB * 8);
    const uint head = kv_head * GROUP + sg % GROUP;
    const uint tb = t0 + (sg / GROUP) * 8;
    const short2 coord = fragment_coord(ushort(lane));   // x: first column, y: row of the fragment

    simdgroup_half8x8 q[16];
    for (uint kk = 0; kk < 16; ++kk)
        simdgroup_load(q[kk], heads_q + ulong(tb) * (HEADS * HEAD_DIM) + head * HEAD_DIM + kk * 8, HEADS * HEAD_DIM);
    simdgroup_float8x8 o[16];
    for (uint j = 0; j < 16; ++j) o[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);

    // Running softmax state of this lane's row, started by the sink.
    const uint t = tb + coord.y;
    float run_max = t < p.tokens ? sinks[ulong(t) * p.proj_stride + head] : 0.0f;
    float run_sum = 1.0f;
    const uint row_end = p.append_row + t;   // cache row of the row's own token
    // This SIMD group's rows are the tokens of the cache rows my_first .. my_last.
    const uint my_first = p.append_row + tb;
    const uint my_last = p.append_row + min(tb + 8, p.tokens) - 1;
    const bool block_valid = tb < p.tokens;
    const bool block_full = tb + 8 <= p.tokens;
    const uint my_lo = p.window > 0 && my_first + 1 > p.window ? my_first + 1 - p.window : 0;   // first key its tiles cover

    const uint first_end = p.append_row + t0;
    const uint last_end = p.append_row + min(t0 + NB * 8, p.tokens) - 1;
    const uint lo = p.window > 0 && first_end + 1 > p.window ? first_end + 1 - p.window : 0;
    const uint shift = my_lo - lo;   // where this block's tiles start, relative to the staged step (0 .. 8 * (NB - 1))

    for (uint kb = lo; kb <= last_end; kb += KT) {
        // Stage the K and V rows kb .. kb + SPAN - 1 of this KV head as half (rows past last_end: zero).
        for (uint idx = tid; idx < SPAN * (HEAD_DIM / 8); idx += THREADS) {
            const uint r = idx / (HEAD_DIM / 8), part = idx % (HEAD_DIM / 8);
            ushort4 k0 = ushort4(0), k1 = ushort4(0), v0 = ushort4(0), v1 = ushort4(0);
            if (kb + r <= last_end) {
                const ulong at = (ulong(kb + r) * KV_HEADS + kv_head) * HEAD_DIM + part * 8;
                k0 = *reinterpret_cast<device const ushort4*>(keys + at);
                k1 = *reinterpret_cast<device const ushort4*>(keys + at + 4);
                v0 = *reinterpret_cast<device const ushort4*>(values + at);
                v1 = *reinterpret_cast<device const ushort4*>(values + at + 4);
            }
            threadgroup half* kd = Ks + r * PA_LD + part * 8;
            threadgroup half* vd = Vs + r * PA_LD + part * 8;
            for (uint i = 0; i < 4; ++i) {
                kd[i] = half(from_bf16_bits(k0[i]));
                kd[4 + i] = half(from_bf16_bits(k1[i]));
                vd[i] = half(from_bf16_bits(v0[i]));
                vd[4 + i] = half(from_bf16_bits(v1[i]));
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);

        const uint tile = kb + shift;   // first key of this SIMD group's tile
        if (block_valid && tile <= my_last && tile + KT > my_lo) {
            const threadgroup half* kt = Ks + shift * PA_LD;
            const threadgroup half* vt = Vs + shift * PA_LD;
            simdgroup_float8x8 s[KF];
            for (uint j = 0; j < KF; ++j) s[j] = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
            for (uint kk = 0; kk < 16; ++kk) {
                simdgroup_half8x8 k[KF];
                for (uint j = 0; j < KF; ++j)
                    simdgroup_load(k[j], kt + j * 8 * PA_LD + kk * 8, PA_LD, ulong2(0, 0), true);
                for (uint j = 0; j < KF; ++j) simdgroup_multiply_accumulate(s[j], q[kk], k[j], s[j]);
            }

            float scores[2 * KF];
            float tile_max = -INFINITY;
            // Every key visible to every row and beyond the mask's extent: no mask, no tests.
            if (block_full && my_first >= tile + KT - 1 + p.rel_cols) {
                for (uint j = 0; j < KF; ++j) {
                    for (uint e = 0; e < 2; ++e) {
                        const float score = s[j].thread_elements()[e] * p.scale;
                        scores[j * 2 + e] = score;
                        tile_max = max(tile_max, score);
                    }
                }
            } else {
                for (uint j = 0; j < KF; ++j) {
                    for (uint e = 0; e < 2; ++e) {
                        const uint key = tile + j * 8 + coord.x + e;
                        const bool visible = t < p.tokens && key <= row_end && (p.window == 0 || row_end - key < p.window);
                        // Loaded unconditionally (index clamped) so that the loads of a tile overlap.
                        const uint dist = min(row_end - min(key, row_end), p.rel_cols - 1);
                        const float mask = from_bf16_bits(rel_mask[(ulong(min(t, p.tokens - 1)) * HEADS + head) * p.rel_cols + dist]);
                        const float score = visible ? s[j].thread_elements()[e] * p.scale + (row_end - key < p.rel_cols ? mask : 0.0f)
                                                    : -INFINITY;
                        scores[j * 2 + e] = score;
                        tile_max = max(tile_max, score);
                    }
                }
            }
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 1));
            tile_max = max(tile_max, simd_shuffle_xor(tile_max, 8));
            const float new_max = max(run_max, tile_max);
            const float factor = fast::exp(run_max - new_max);
            simdgroup_half8x8 prob[KF];
            float tile_sum = 0.0f;
            for (uint j = 0; j < KF; ++j) {
                const float p0 = fast::exp(scores[j * 2] - new_max), p1 = fast::exp(scores[j * 2 + 1] - new_max);
                tile_sum += p0 + p1;
                prob[j].thread_elements()[0] = half(p0);
                prob[j].thread_elements()[1] = half(p1);
            }
            tile_sum += simd_shuffle_xor(tile_sum, 1);
            tile_sum += simd_shuffle_xor(tile_sum, 8);
            run_sum = run_sum * factor + tile_sum;
            run_max = new_max;
            // Multiplying by exactly 1 changes nothing, so the rescale is skipped when no row of the
            // SIMD group raised its maximum (the same bits either way).
            if (simd_any(factor != 1.0f)) {
                simdgroup_float8x8 diag;
                diag.thread_elements()[0] = coord.x == coord.y ? factor : 0.0f;
                diag.thread_elements()[1] = coord.x + 1 == coord.y ? factor : 0.0f;
                for (uint j = 0; j < 16; ++j) {
                    simdgroup_float8x8 scaled = make_filled_simdgroup_matrix<float, 8, 8>(0.0f);
                    simdgroup_multiply_accumulate(scaled, diag, o[j], scaled);
                    o[j] = scaled;
                }
            }
            for (uint kk = 0; kk < KF; ++kk) {
                for (uint j = 0; j < 16; ++j) {
                    simdgroup_half8x8 v;
                    simdgroup_load(v, vt + kk * 8 * PA_LD + j * 8, PA_LD);
                    simdgroup_multiply_accumulate(o[j], prob[kk], v, o[j]);
                }
            }
        }
        threadgroup_barrier(mem_flags::mem_threadgroup);
    }

    if (t < p.tokens) {
        const float total = run_sum;
        for (uint j = 0; j < 16; ++j) {
            for (uint e = 0; e < 2; ++e) {
                const uint d = j * 8 + coord.x + e;
                const float attention = round_bf16(o[j].thread_elements()[e] / total);
                const float g = gate[ulong(t) * p.proj_stride + head * HEAD_DIM + d];
                const float y = 1.0f / (1.0f + precise::exp(abs(g)));
                gated[ulong(t) * (HEADS * HEAD_DIM) + head * HEAD_DIM + d] = round_bf16(attention * (g < 0 ? y : 1.0f - y));
            }
        }
    }
}

// Production: 3 token blocks (24 tokens) per threadgroup, 32 keys per step. `pat_1_32` (one block, the
// layout of the kernel this one replaced) stays for the probe `tests/probe_attn.rs`.
template [[host_name("prefill_attention_tiled")]] [[kernel]] decltype(prefill_attention_tiled_t<3, 32>) prefill_attention_tiled_t<3, 32>;
template [[host_name("pat_1_32")]] [[kernel]] decltype(prefill_attention_tiled_t<1, 32>) prefill_attention_tiled_t<1, 32>;
