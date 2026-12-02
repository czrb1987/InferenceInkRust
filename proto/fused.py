"""Fused single-token MoE kernels for Inkling 2 Mini (prototype, measurement only)."""
import mlx.core as mx
from mlx_vlm.models.masked_quantized import _HEADER, _global_scale
from mlx_vlm.models.inkling2.language import _route

_UPGATE = r"""
uint route = threadgroup_position_in_grid.z;
uint lane = thread_index_in_simdgroup;
int row0 = threadgroup_position_in_grid.y * (2 * RPS) + simdgroup_index_in_threadgroup * RPS;
int e = experts[route];
const int WS = K / 2, SS = K / 16;
const size_t base = size_t(e) * N + row0;
const device uchar* wu = (const device uchar*)up_w + base * WS;
const device uchar* wg = (const device uchar*)gate_w + base * WS;
const device uchar* su = up_s + base * SS;
const device uchar* sg = gate_s + base * SS;
float au[RPS] = {}, ag[RPS] = {};
for (int block = 0; block < K; block += 256) {
    int col = block + int(lane) * 8;
    if (col >= K) break;
    float xv[8];
    #pragma unroll
    for (int i = 0; i < 8; ++i) xv[i] = float(x[col + i]);
    #pragma unroll
    for (int r = 0; r < RPS; ++r) {
        uint pu = *(const device uint*)(wu + r * WS + col / 2);
        uint pg = *(const device uint*)(wg + r * WS + col / 2);
        float du = 0, dg = 0;
        #pragma unroll
        for (int i = 0; i < 8; i += 4) {
            du += (xv[i] * DEC((pu >> (4 * i)))
                 + xv[i + 1] * DEC((pu >> (4 * i + 4)))
                 + xv[i + 2] * DEC((pu >> (4 * i + 8)))
                 + xv[i + 3] * DEC((pu >> (4 * i + 12))));
            dg += (xv[i] * DEC((pg >> (4 * i)))
                 + xv[i + 1] * DEC((pg >> (4 * i + 4)))
                 + xv[i + 2] * DEC((pg >> (4 * i + 8)))
                 + xv[i + 3] * DEC((pg >> (4 * i + 12))));
        }
        au[r] += du * dequantize_scale<float, 16>(su[r * SS + col / 16]);
        ag[r] += dg * dequantize_scale<float, 16>(sg[r * SS + col / 16]);
    }
}
const float fu = up_g[e] / (F8E4M3_MAX * F4E2M1_MAX), fg = gate_g[e] / (F8E4M3_MAX * F4E2M1_MAX);
const float gate_cap = caps[0], up_cap = caps[1];
#pragma unroll
for (int r = 0; r < RPS; ++r) {
    float u = float(bfloat16_t(simd_sum(au[r]) * fu));
    float g = float(bfloat16_t(simd_sum(ag[r]) * fg));
    float a = metal::tanh(g / gate_cap) * gate_cap * (1.0f / (1.0f + metal::exp(-g)))
            * metal::tanh(u / up_cap) * up_cap;
    if (lane == 0) act[route * N + row0 + r] = bfloat16_t(a);
}
"""

_DOWN = r"""
uint lane = thread_index_in_simdgroup;
int row0 = threadgroup_position_in_grid.y * (2 * RPS) + simdgroup_index_in_threadgroup * RPS;
const int WS = K / 2, SS = K / 16;
float acc[RPS] = {};
for (int route = 0; route < R; ++route) {
    int e = experts[route];
    const size_t base = size_t(e) * N + row0;
    const device uchar* wd = (const device uchar*)w + base * WS;
    const device uchar* sd = s + base * SS;
    float part[RPS] = {};
    for (int block = 0; block < K; block += 256) {
        int col = block + int(lane) * 8;
        if (col >= K) break;
        float xv[8];
        #pragma unroll
        for (int i = 0; i < 8; ++i) xv[i] = float(act[route * K + col + i]);
        #pragma unroll
        for (int r = 0; r < RPS; ++r) {
            uint p = *(const device uint*)(wd + r * WS + col / 2);
            float d = 0;
            #pragma unroll
            for (int i = 0; i < 8; i += 4) {
                d += (xv[i] * DEC((p >> (4 * i)))
                    + xv[i + 1] * DEC((p >> (4 * i + 4)))
                    + xv[i + 2] * DEC((p >> (4 * i + 8)))
                    + xv[i + 3] * DEC((p >> (4 * i + 12))));
            }
            part[r] += d * dequantize_scale<float, 16>(sd[r * SS + col / 16]);
        }
    }
    const float f = g[e] / (F8E4M3_MAX * F4E2M1_MAX);
    #pragma unroll
    for (int r = 0; r < RPS; ++r)
        acc[r] += float(bfloat16_t(simd_sum(part[r]) * f)) * rw[route];
}
if (lane == 0) {
    #pragma unroll
    for (int r = 0; r < RPS; ++r) out[row0 + r] = bfloat16_t(acc[r]);
}
"""

DECODERS = {
    "ref": "#define DEC(v) Dequantize<4>{}(uchar(v))",
    "lut": """constant float FP4LUT[16] = {0.0f, 0.5f, 1.0f, 1.5f, 2.0f, 3.0f, 4.0f, 6.0f,
                                           -0.0f, -0.5f, -1.0f, -1.5f, -2.0f, -3.0f, -4.0f, -6.0f};
#define DEC(v) FP4LUT[(v) & 15u]""",
    "int": """inline float fp4dec(uint v) {
    uint m = v & 7u, e = m >> 1, man = m & 1u;
    uint q = e == 0u ? man : ((2u | man) << (e - 1u));
    float f = float(q) * 0.5f;
    return (v & 8u) ? -f : f;
}
#define DEC(v) fp4dec(v)""",
}
VARIANT = {"dec": "ref", "rps": 4}
def _kernels():
    key = (VARIANT["dec"], VARIANT["rps"])
    if key not in _CACHE:
        hdr = _HEADER + "\n" + DECODERS[key[0]] + "\n#define RPS %d\n" % key[1]
        _CACHE[key] = (
            mx.fast.metal_kernel(name="inkling2_fused_upgate", header=hdr, source=_UPGATE,
                input_names=["x", "up_w", "up_s", "up_g", "gate_w", "gate_s", "gate_g", "experts", "caps"],
                output_names=["act"], compile_options={"math_mode": "safe"}),
            mx.fast.metal_kernel(name="inkling2_fused_down", header=hdr, source=_DOWN,
                input_names=["act", "w", "s", "g", "experts", "rw"],
                output_names=["out"], compile_options={"math_mode": "safe"}))
    return _CACHE[key]
_CACHE = {}
_unused = dict(
    name="inkling2_fused_upgate", header=_HEADER, source=_UPGATE,
    input_names=["x", "up_w", "up_s", "up_g", "gate_w", "gate_s", "gate_g", "experts", "caps"],
    output_names=["act"], compile_options={"math_mode": "safe"})
_kB = mx.fast.metal_kernel(
    name="inkling2_fused_down", header=_HEADER, source=_DOWN,
    input_names=["act", "w", "s", "g", "experts", "rw"],
    output_names=["out"], compile_options={"math_mode": "safe"})


class FusedMoE:
    """Precomputed handles for one SparseMoE layer."""
    def __init__(self, moe):
        sm = moe.switch_mlp
        self.moe = moe
        self.up, self.gate, self.down = sm.up_proj, sm.gate_proj, sm.down_proj
        self.gu, self.gg, self.gd = (_global_scale(l) for l in (self.up, self.gate, self.down))
        self.caps = mx.array([sm.activation.gate_cap, sm.activation.up_cap], mx.float32)
        self.K, self.N = self.up.input_dims, self.up.output_dims
        mx.eval(self.gu, self.gg, self.gd, self.caps)

    def __call__(self, x):                       # x: (1, 1, K) bf16
        m = self.moe
        idx, w = _route(x, m.gate_weight, m.e_score_correction_bias, m.top_k, m.route_scale)
        experts = idx.reshape(-1).astype(mx.int32)
        R = experts.size
        _kA, _kB = _kernels(); rps = VARIANT['rps']
        act = _kA(inputs=[x.reshape(-1), self.up.weight, self.up.scales, self.gu,
                          self.gate.weight, self.gate.scales, self.gg, experts, self.caps],
                  template=[("K", self.K), ("N", self.N)],
                  grid=(32, self.N // rps, R), threadgroup=(32, 2, 1),
                  output_shapes=[(R, self.N)], output_dtypes=[mx.bfloat16])[0]
        out = _kB(inputs=[act, self.down.weight, self.down.scales, self.gd, experts, w.reshape(-1)],
                  template=[("K", self.N), ("N", self.K), ("R", R)],
                  grid=(32, self.K // rps, 1), threadgroup=(32, 2, 1),
                  output_shapes=[(self.K,)], output_dtypes=[mx.bfloat16])[0]
        return out.reshape(x.shape)
