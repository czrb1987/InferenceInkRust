// Kernels used by tests/gpu.rs only.

// Wrapping 64-bit sum of the 32-bit words of `words[0 .. n_words)`; each thread writes its
// own partial sum so the CPU finishes the reduction.
kernel void sum_words(device const uint* words [[buffer(0)]],
                      device ulong* partials [[buffer(1)]],
                      constant ulong& n_words [[buffer(2)]],
                      uint thread_id [[thread_position_in_grid]],
                      uint thread_count [[threads_per_grid]]) {
    ulong sum = 0;
    for (ulong i = thread_id; i < n_words; i += thread_count) {
        sum += words[i];
    }
    partials[thread_id] = sum;
}

// Per SIMD group: lane 0 writes simd_sum(lane + 1000 * simdgroup_index).
kernel void simd_probe(device float* out [[buffer(0)]],
                       uint lane [[thread_index_in_simdgroup]],
                       uint simdgroup [[simdgroup_index_in_threadgroup]],
                       uint2 group [[threadgroup_position_in_grid]],
                       uint2 groups [[threadgroups_per_grid]]) {
    float total = simd_sum(float(lane) + 1000.0f * float(simdgroup));
    if (lane == 0) {
        out[group.x + groups.x * simdgroup] = total;
    }
}

// Writes 1 where fast math would have assumed no NaN: `isnan` of a NaN read from memory.
kernel void nan_probe(device const uint* bits [[buffer(0)]],
                      device uint* out [[buffer(1)]]) {
    out[0] = isnan(as_type<float>(bits[0])) ? 1u : 0u;
}

// Minimal dispatch with the shape of a model kernel: two buffers and a constant.
kernel void bump(device const uint* in [[buffer(0)]],
                 device atomic_uint* counter [[buffer(1)]],
                 constant uint& step [[buffer(2)]]) {
    atomic_fetch_add_explicit(counter, in[0] * step, memory_order_relaxed);
}
