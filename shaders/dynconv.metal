// DynamicShortConvolution of the global layers (reference: `DynamicShortConvolution`): the
// per-head tap weights are `static_weight` plus a projection of the layer input. Kernels: one
// convolution of one token (`dynamic_conv`, the oracle), k and v together (`dynamic_conv_pair`,
// decode) and a chunk of tokens (`dynamic_conv_batch`, prefill).

struct DynConvParams {
    uint channels;
    uint heads;
};

// One thread per channel. Tap `lag` multiplies the row `lag` steps in the past (lag 0 is the
// current input, lag 3 the oldest state row), the opposite order to the static convolution's
// weights. The reference accumulates in FP32 from zero, adds the input skip, divides by
// sqrt(2 * 4 + 1) = 3 and rounds to BF16. `state` holds the 3 previous rows (FP32, oldest
// first) and is advanced in place; a thread only touches its own channel.
kernel void dynamic_conv(device const ushort* static_weight [[buffer(0)]],   // BF16 [4, channels]
                         device const float* dynamic [[buffer(1)]],          // [heads, 4]
                         device const float* x [[buffer(2)]],
                         device float* state [[buffer(3)]],                  // [3, channels]
                         device float* out [[buffer(4)]],
                         constant DynConvParams& p [[buffer(5)]],
                         uint c [[thread_position_in_grid]]) {
    if (c >= p.channels) return;
    const uint head = c / (p.channels / p.heads);
    const float input = x[c];
    float acc = 0.0f;
    for (uint lag = 0; lag < 4; ++lag) {
        const float value = lag == 0 ? input : state[(3 - lag) * p.channels + c];
        const float tap = from_bf16_bits(static_weight[lag * p.channels + c]) + dynamic[head * 4 + lag];
        acc += value * tap;
    }
    out[c] = round_bf16((acc + input) / 3.0f);
    state[0 * p.channels + c] = state[1 * p.channels + c];
    state[1 * p.channels + c] = state[2 * p.channels + c];
    state[2 * p.channels + c] = input;
}

// `dynamic_conv` of the k and the v convolution of a layer in one dispatch (grid row 0: k, row 1: v);
// the same arithmetic per channel, only the bindings differ.
kernel void dynamic_conv_pair(device const ushort* static_weight_k [[buffer(0)]],
                              device const float* dynamic_k [[buffer(1)]],
                              device const float* x_k [[buffer(2)]],
                              device float* state_k [[buffer(3)]],
                              device float* out_k [[buffer(4)]],
                              device const ushort* static_weight_v [[buffer(5)]],
                              device const float* dynamic_v [[buffer(6)]],
                              device const float* x_v [[buffer(7)]],
                              device float* state_v [[buffer(8)]],
                              device float* out_v [[buffer(9)]],
                              constant DynConvParams& p [[buffer(10)]],
                              uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x;
    if (c >= p.channels) return;
    const bool v = gid.y != 0;
    device const ushort* static_weight = v ? static_weight_v : static_weight_k;
    device const float* dynamic = v ? dynamic_v : dynamic_k;
    device const float* x = v ? x_v : x_k;
    device float* state = v ? state_v : state_k;
    device float* out = v ? out_v : out_k;
    const uint head = c / (p.channels / p.heads);
    const float input = x[c];
    float acc = 0.0f;
    for (uint lag = 0; lag < 4; ++lag) {
        const float value = lag == 0 ? input : state[(3 - lag) * p.channels + c];
        const float tap = from_bf16_bits(static_weight[lag * p.channels + c]) + dynamic[head * 4 + lag];
        acc += value * tap;
    }
    out[c] = round_bf16((acc + input) / 3.0f);
    state[0 * p.channels + c] = state[1 * p.channels + c];
    state[1 * p.channels + c] = state[2 * p.channels + c];
    state[2 * p.channels + c] = input;
}

struct DynConvBatchParams {
    uint channels;
    uint heads;
    uint tokens;
    uint in_stride;     // floats between the rows of consecutive tokens of x
    uint taps_stride;
    uint out_stride;
};

// The same convolution over the rows of a prefill chunk: one thread per (channel, token).
// Row t needs the inputs of t-3..t, from the chunk or from `state` (the three rows before it),
// which is not modified here (`conv_state_update` advances it afterwards).
kernel void dynamic_conv_batch(device const ushort* static_weight [[buffer(0)]],   // BF16 [4, channels]
                               device const float* dynamic [[buffer(1)]],          // [tokens][heads, 4]
                               device const float* x [[buffer(2)]],
                               device const float* state [[buffer(3)]],            // [3, channels]
                               device float* out [[buffer(4)]],
                               constant DynConvBatchParams& p [[buffer(5)]],
                               uint2 gid [[thread_position_in_grid]]) {
    const uint c = gid.x, t = gid.y;
    if (c >= p.channels || t >= p.tokens) return;
    const uint head = c / (p.channels / p.heads);
    const float input = x[t * p.in_stride + c];
    float acc = 0.0f;
    for (uint lag = 0; lag < 4; ++lag) {
        float value = input;
        if (lag > 0) value = t >= lag ? x[(t - lag) * p.in_stride + c] : state[(3 + t - lag) * p.channels + c];
        const float tap = from_bf16_bits(static_weight[lag * p.channels + c]) + dynamic[t * p.taps_stride + head * 4 + lag];
        acc += value * tap;
    }
    out[t * p.out_stride + c] = round_bf16((acc + input) / 3.0f);
}
