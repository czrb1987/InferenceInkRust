// Row moves for the engine's state: saved block states and the sliding-window compaction.

// dst[i] = src[i] for `count` 32-bit words (FP32 rows, or pairs of BF16 cache elements).
// The ranges must not overlap.
kernel void copy_words(device const uint* src [[buffer(0)]],
                       device uint* dst [[buffer(1)]],
                       constant uint& count [[buffer(2)]],
                       uint i [[thread_position_in_grid]]) {
    if (i < count) dst[i] = src[i];
}

struct CopyRowsParams {
    uint words;
    uint tokens;
    uint src_stride;   // 32-bit words between the sources / destinations of consecutive rows
    uint dst_stride;
};

// dst[row * dst_stride + i] = src[row * src_stride + i] for `words` words of each of `tokens`
// rows (grid x: words, grid y: rows). The ranges must not overlap.
kernel void copy_rows(device const uint* src [[buffer(0)]],
                      device uint* dst [[buffer(1)]],
                      constant CopyRowsParams& p [[buffer(2)]],
                      uint2 gid [[thread_position_in_grid]]) {
    if (gid.x < p.words && gid.y < p.tokens) dst[gid.y * p.dst_stride + gid.x] = src[gid.y * p.src_stride + gid.x];
}
