// Prepended to every shader file. Compiled with fast math off (see src/gpu/kernel.rs).
#include <metal_stdlib>
using namespace metal;

// Round an FP32 value to the nearest BF16 (ties to even) and return it as FP32. BF16 is the
// upper 16 bits of an IEEE float; the reference model rounds at specific points and the
// engine reproduces them with this function. Inf and NaN pass through unchanged.
inline float round_bf16(float x) {
    uint bits = as_type<uint>(x);
    if ((bits & 0x7F800000u) == 0x7F800000u) return x;
    bits += 0x7FFFu + ((bits >> 16) & 1u);
    return as_type<float>(bits & 0xFFFF0000u);
}

// The BF16 bit pattern of an FP32 value (for 16-bit storage) and back.
inline ushort to_bf16_bits(float x) { return ushort(as_type<uint>(round_bf16(x)) >> 16); }
inline float from_bf16_bits(ushort b) { return as_type<float>(uint(b) << 16); }

// The four checkpoint shards are bound whole by kernels that serve several tensors (see
// `Weights::locate` on the host); a tensor is (shard, byte offset). Offsets travel as two u32.
inline device const uchar* pick_shard(uint index, device const uchar* s0, device const uchar* s1,
                                      device const uchar* s2, device const uchar* s3) {
    return index == 0 ? s0 : index == 1 ? s1 : index == 2 ? s2 : s3;
}
inline ulong join_offset(uint low, uint high) { return (ulong(high) << 32) | ulong(low); }

// ShortConvolution (kernel 4) of one channel `c` of `channels`: `state` holds the 3 previous
// rows [3, channels] (FP32) and is advanced in place, `weight` is BF16 [channels, 4, 1]. The
// convolution with its input skip and 1/sqrt(5) scale is rounded to BF16 first, then the FP32
// residual is added (the reference's BF16 `T(...)` before `result +=`); the caller rounds the
// result if its call site wants BF16. A thread must only ever touch its own channel.
inline float short_conv_step(device const ushort* weight, device float* state, uint channels,
                             uint c, float input, bool has_residual, float residual) {
    float value = 0.0f;
    for (uint j = 0; j < 3; ++j) value += state[j * channels + c] * from_bf16_bits(weight[c * 4 + j]);
    value += input * from_bf16_bits(weight[c * 4 + 3]);
    float result = round_bf16((value + input) / 2.23606797749979f);
    if (has_residual) result += residual;
    state[c] = state[channels + c];
    state[channels + c] = state[2 * channels + c];
    state[2 * channels + c] = input;
    return result;
}

// a * b rounded on its own, so that a following addition is not fused with it: the bit round
// trip hides the multiply from the compiler, so `product(a, b) + c` is a rounded product and a
// sum, not an fma.
inline float product(float a, float b) { return as_type<float>(as_type<uint>(a * b)); }

// Position of a lane's two elements of an 8x8 simdgroup matrix: (first column, row).
inline short2 fragment_coord(ushort lane) {
    const short qid = lane / 4;
    return short2((qid & 2) * 2 + (lane % 2) * 2, (qid & 4) + ((lane / 2) % 4));
}
