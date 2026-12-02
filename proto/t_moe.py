import sys, time
sys.path.insert(0, sys.argv[2])
import mlx.core as mx
from mlx_vlm import load
from fused import FusedMoE
model, _ = load(sys.argv[1]); tm = model.language_model.model; visits = tm.layer_indices
def bench(name, fn, n=30, per=48):
    for _ in range(3): mx.eval(fn())
    t = time.perf_counter()
    for _ in range(n): mx.eval(fn())
    d = (time.perf_counter() - t) / n
    print(f"{name:44s} {d*1000:7.2f} ms/token ({d/per*1e6:6.1f} us/visit)", flush=True); return d
# T1 raw GPU read throughput
big = mx.zeros((1 << 28,), mx.uint32); mx.eval(big)       # 1 GiB
k = mx.fast.metal_kernel(name="rawsum", input_names=["a"], output_names=["o"], source="""
    uint i = thread_position_in_grid.x; uint s = 0;
    for (uint j = 0; j < 1024; ++j) s += a[i * 1024 + j];
    o[i] = s;""")
f = lambda: k(inputs=[big], grid=(big.size // 1024, 1, 1), threadgroup=(256, 1, 1), output_shapes=[(big.size // 1024,)], output_dtypes=[mx.uint32])[0]
d = bench("T1 raw read of 1 GiB (uint32 sum)", f, n=10, per=1); print(f"   -> {1.0737/d:.0f} GB/s"); del big
# T2 fused MoE
mx.random.seed(0)
xs = [(mx.random.normal((1, 1, 2304)) * s).astype(mx.bfloat16) for s in (0.3, 1.0, 3.0)]
fm = {i: FusedMoE(tm.layers[i].mlp) for i in set(visits)}
worst = 0
for i in sorted(set(visits)):
    for x in xs:
        a = tm.layers[i].mlp(x).astype(mx.float32); b = fm[i](x).astype(mx.float32)
        worst = max(worst, (mx.abs(a - b).max() / (mx.abs(a).max() + 1e-9)).item())
        exact = mx.mean((a == b).astype(mx.float32)).item()
print(f"parity vs reference: worst relative max-diff {worst:.2e}; last layer exact-equal fraction {exact:.4f}")
x = xs[1]
ref = bench("reference MoE, 48 visits", lambda: [tm.layers[i].mlp(x) for i in visits])
new = bench("fused MoE, 48 visits", lambda: [fm[i](x) for i in visits])
from mlx_vlm.models.inkling2.language import _route
bench("  routing alone, 48 visits", lambda: [_route(x, tm.layers[i].mlp.gate_weight, tm.layers[i].mlp.e_score_correction_bias, 8, tm.layers[i].mlp.route_scale)[1] for i in visits])
print(f"speedup {ref/new:.2f}x; weights read per visit 31.8 MB -> {31.85e-3*48/new:.0f} GB/s incl. routing")
