import sys, time
import mlx.core as mx
from mlx_vlm import load
model, processor = load(sys.argv[1])
lm = model.language_model; tm = lm.model
visits = tm.layer_indices
x = (mx.random.normal((1, 1, 2304)) ).astype(mx.bfloat16); mx.eval(x)
def bench(name, fn, n=20):
    for _ in range(3): mx.eval(fn())
    t = time.perf_counter()
    for _ in range(n): mx.eval(fn())
    print(f"{name:42s} {(time.perf_counter()-t)/n*1000:7.2f} ms/token", flush=True)
def moe():
    return [tm.layers[i].mlp(x) for i in visits]
def route_only():
    from mlx_vlm.models.inkling2.language import _route
    return [_route(x, tm.layers[i].mlp.gate_weight, tm.layers[i].mlp.e_score_correction_bias, 8, tm.layers[i].mlp.route_scale)[1] for i in visits]
def proj():
    o = []
    for i in visits:
        a = tm.layers[i].self_attn
        q = a.q_proj(x); o += [q, a.k_proj(x), a.v_proj(x), a.r_proj(x), a.gate_proj(x), a.sink_proj(x), a.o_proj(q)]
    return o
def proj_chain():   # same matmuls, summed to one output per visit (fewer eval outputs)
    o = []
    for i in visits:
        a = tm.layers[i].self_attn
        q = a.q_proj(x)
        o.append(a.o_proj(q + a.gate_proj(x)) + mx.sum(a.k_proj(x)) + mx.sum(a.v_proj(x)) + mx.sum(a.r_proj(x)) + mx.sum(a.sink_proj(x)))
    return o
def tiny(k):
    def f():
        y = x.astype(mx.float32)
        for _ in range(k): y = y * 1.0001 + 0.5
        return y
    return f
def tiny_reduce(k):
    def f():
        y = x.astype(mx.float32)
        for _ in range(k): y = y / (mx.sqrt(mx.mean(mx.square(y), axis=-1, keepdims=True)) + 1.0)
        return y
    return f
bench("48x MoE (route + 3 gather_qmm + combine)", moe)
bench("48x route only", route_only)
bench("48x attention projections (7 qmv)", proj)
bench("48x attention projections chained", proj_chain)
bench("2000 elementwise ops chain (fusable?)", tiny(1000))
bench("1000 norm-like steps (5 ops each)", tiny_reduce(1000))
from mlx_vlm.models.inkling2.language import _attention_residual
st = mx.random.normal((1,1,5,2304)).astype(mx.bfloat16); qy = mx.random.normal((2304,))
bench("96x attention_residual", lambda: [_attention_residual(st, qy, True) for _ in range(96)])
c = tm.layers[8].controllers["attn"]; xf = x.astype(mx.float32)
bench("96x message controller", lambda: [c(xf, xf) for _ in range(96)])
