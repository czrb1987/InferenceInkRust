import sys, time
sys.path.insert(0, sys.argv[2])
import mlx.core as mx
from mlx_vlm import load
import fused
model, _ = load(sys.argv[1]); tm = model.language_model.model; visits = tm.layer_indices
mx.random.seed(0); x = mx.random.normal((1, 1, 2304)).astype(mx.bfloat16)
fm = {i: fused.FusedMoE(tm.layers[i].mlp) for i in set(visits)}
def bench(fn, n=40):
    for _ in range(4): mx.eval(fn())
    t = time.perf_counter()
    for _ in range(n): mx.eval(fn())
    return (time.perf_counter() - t) / n
ref_out = [tm.layers[i].mlp(x) for i in visits]; mx.eval(ref_out)
d = bench(lambda: [tm.layers[i].mlp(x) for i in visits]); print(f"reference            {d*1000:6.2f} ms/token  {d/48*1e6:6.1f} us/visit", flush=True)
base = None
for dec in ("ref", "lut", "int"):
    for rps in (4, 8):
        fused.VARIANT.update(dec=dec, rps=rps)
        try:
            out = [fm[i](x) for i in visits]; mx.eval(out)
            eq = sum(mx.mean((a.astype(mx.float32) == b.astype(mx.float32)).astype(mx.float32)).item() for a, b in zip(out, ref_out)) / 48
            if base is None: base = out
            same0 = all(mx.array_equal(a, b).item() for a, b in zip(out, base))
            d = bench(lambda: [fm[i](x) for i in visits])
            print(f"fused dec={dec:3s} rps={rps}  {d*1000:6.2f} ms/token  {d/48*1e6:6.1f} us/visit  bit-equal to reference {eq:.4f}  identical to first variant {same0}", flush=True)
        except Exception as e: print(dec, rps, "FAILED", repr(e)[:400], flush=True)
