import sys, time
sys.path.insert(0, sys.argv[2])
import mlx.core as mx
from mlx_vlm import load
import fused
model, _ = load(sys.argv[1]); tm = model.language_model.model; visits = tm.layer_indices
mx.random.seed(0); x = mx.random.normal((1, 1, 2304)).astype(mx.bfloat16); xo = mx.random.normal((1, 1, 3072)).astype(mx.bfloat16); mx.eval(x, xo)
fused.VARIANT.update(dec="lut", rps=4)
fm = {i: fused.FusedMoE(tm.layers[i].mlp) for i in set(visits)}
def bench(name, fn, n=40):
    for _ in range(4): mx.eval(fn())
    t = time.perf_counter()
    for _ in range(n): mx.eval(fn())
    d = (time.perf_counter() - t) / n
    print(f"{name:58s} {d*1000:6.2f} ms/token  {d/48*1e6:6.1f} us/visit", flush=True); return d
cat = {}
for i in set(visits):
    a = tm.layers[i].self_attn
    ps = [a.q_proj, a.gate_proj, a.k_proj, a.v_proj, a.r_proj, a.sink_proj]
    cat[i] = (mx.concatenate([p.weight for p in ps], 0), mx.concatenate([p.scales for p in ps], 0), mx.concatenate([p.biases for p in ps], 0), ps[0]); mx.eval(cat[i][:3])
q = cat[8][3]; print("concatenated projection rows:", cat[8][0].shape, "mode", q.mode, "bits", q.bits, "group", q.group_size, type(q).__name__)
def sep(i):
    a = tm.layers[i].self_attn
    return [a.q_proj(x), a.gate_proj(x), a.k_proj(x), a.v_proj(x), a.r_proj(x), a.sink_proj(x)]
def one(i):
    q = cat[i][3]; return mx.quantized_matmul(x, cat[i][0], scales=cat[i][1], biases=cat[i][2], group_size=q.group_size, bits=q.bits, mode=q.mode, transpose=True)
def oproj(i): return tm.layers[i].self_attn.o_proj(xo)
p6 = bench("6 input projections, separate (engine today)", lambda: [sep(i) for i in visits])
p1 = bench("6 input projections as one matmul", lambda: [one(i) for i in visits])
po = bench("output projection", lambda: [oproj(i) for i in visits])
mo = bench("fused MoE incl. routing", lambda: [fm[i](x) for i in visits])
al = bench("all of the above chained per visit", lambda: [[one(i), oproj(i), fm[i](x)] for i in visits])
print(f"weight work per token, fused: {al*1000:.1f} ms  (today's engine spends 38 ms on GPU per token in total)")
