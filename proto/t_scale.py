import sys, time
sys.path.insert(0, sys.argv[2])
import mlx.core as mx
from mlx_vlm import load
import fused
from mlx_vlm.models.inkling2.language import _route
model, _ = load(sys.argv[1]); tm = model.language_model.model; visits = tm.layer_indices
mx.random.seed(0); x = mx.random.normal((1, 1, 2304)).astype(mx.bfloat16)
fused.VARIANT.update(dec="lut", rps=4)
fm = {i: fused.FusedMoE(tm.layers[i].mlp) for i in set(visits)}
def bench(fn, n=40):
    for _ in range(4): mx.eval(fn())
    t = time.perf_counter()
    for _ in range(n): mx.eval(fn())
    return (time.perf_counter() - t) / n / 48 * 1e6
kA, kB = fused._kernels()
routes = {}
for i in set(visits):
    m = tm.layers[i].mlp
    idx, w = _route(x, m.gate_weight, m.e_score_correction_bias, m.top_k, m.route_scale)
    routes[i] = (idx.reshape(-1).astype(mx.int32), w.reshape(-1)); mx.eval(routes[i])
def A(i, R):
    f = fm[i]; ex = mx.arange(R).astype(mx.int32) * 2 if R != 8 else routes[i][0]
    return kA(inputs=[x.reshape(-1), f.up.weight, f.up.scales, f.gu, f.gate.weight, f.gate.scales, f.gg, ex, f.caps],
              template=[("K", f.K), ("N", f.N)], grid=(32, f.N // 4, R), threadgroup=(32, 2, 1), output_shapes=[(R, f.N)], output_dtypes=[mx.bfloat16])[0]
print("kernel A (up+gate+act) alone, per visit:")
for R in (1, 2, 4, 8, 16, 32, 64):
    d = bench(lambda: [A(i, R) for i in visits]); mb = R * 1152 * 2304 * 2 / 2 / 1e6
    print(f"  routes={R:2d}  {d:7.1f} us  weights {mb:6.1f} MB  -> {mb/1e3/(d*1e-6):5.0f} GB/s", flush=True)
acts = {i: A(i, 8) for i in set(visits)}; mx.eval(acts)
def Bk(i):
    f = fm[i]
    return kB(inputs=[acts[i], f.down.weight, f.down.scales, f.gd, routes[i][0], routes[i][1]], template=[("K", f.N), ("N", f.K), ("R", 8)],
              grid=(32, f.K // 4, 1), threadgroup=(32, 2, 1), output_shapes=[(f.K,)], output_dtypes=[mx.bfloat16])[0]
d = bench(lambda: [Bk(i) for i in visits]); print(f"kernel B (down+combine) alone: {d:.1f} us  -> {10.6e-3/(d*1e-6):.0f} GB/s")
null = mx.fast.metal_kernel(name="nullk", input_names=["a"], output_names=["o"], source="if (thread_index_in_simdgroup == 0) o[threadgroup_position_in_grid.z * 1152 + threadgroup_position_in_grid.y * 8 + simdgroup_index_in_threadgroup * 4] = a[0];")
d = bench(lambda: [null(inputs=[x.reshape(-1) + float(i)], grid=(32, 288, 8), threadgroup=(32, 2, 1), output_shapes=[(8, 1152)], output_dtypes=[mx.bfloat16])[0] for i in range(48)])
print(f"empty kernel with the same grid (+1 add): {d:.1f} us")
a = tm.layers[8].self_attn
d = bench(lambda: [tm.layers[i].self_attn.q_proj(x) for i in visits]); print(f"MLX qmv q_proj 3072x2304 (3.5 MB): {d:.1f} us -> {3.54e-3/(d*1e-6):.0f} GB/s")
