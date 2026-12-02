import sys
sys.path.insert(0, sys.argv[2])
import mlx.core as mx
from mlx_vlm import load
from mlx_vlm.models.inkling2.language import _route, _combine_routes
import fused
model, _ = load(sys.argv[1]); tm = model.language_model.model
m = tm.layers[8].mlp; sm = m.switch_mlp; f = fused.FusedMoE(m)
mx.random.seed(0); x = mx.random.normal((1, 1, 2304)).astype(mx.bfloat16)
idx, w = _route(x, m.gate_weight, m.e_score_correction_bias, m.top_k, m.route_scale)
xe = mx.expand_dims(x, (-2, -3))
up = sm.up_proj(xe, idx); gate = sm.gate_proj(xe, idx)
print("ref shapes", up.shape, up.dtype, idx.dtype, idx.reshape(-1).tolist())
act_ref = sm.activation(up, gate)
down_ref = sm.down_proj(act_ref, idx)
experts = idx.reshape(-1).astype(mx.int32)
act = fused._kA(inputs=[x.reshape(-1), f.up.weight, f.up.scales, f.gu, f.gate.weight, f.gate.scales, f.gg, experts, f.caps],
          template=[("K", f.K), ("N", f.N)], grid=(32, f.N // 8 * 2, 8), threadgroup=(32, 2, 1), output_shapes=[(8, f.N)], output_dtypes=[mx.bfloat16])[0]
def cmp(name, a, b):
    a = a.astype(mx.float32).reshape(b.shape); b = b.astype(mx.float32)
    print(f"{name:10s} exact {mx.mean((a==b).astype(mx.float32)).item():.4f}  maxabs {mx.abs(a-b).max().item():.3e}  scale {mx.abs(b).max().item():.3e}")
cmp("act", act, act_ref)
full_ref = sm(x, idx); cmp("sm(x,idx) vs manual", down_ref.squeeze(-2), full_ref)
comb_ref = _combine_routes(full_ref, w)
out = f(x); cmp("out", out, m(x)); cmp("comb", comb_ref, m(x))
# down stage with reference activations
o2 = fused._kB(inputs=[act_ref.reshape(8, -1), f.down.weight, f.down.scales, f.gd, experts, w.reshape(-1)], template=[("K", f.N), ("N", f.K), ("R", 8)],
        grid=(32, f.K // 8 * 2, 1), threadgroup=(32, 2, 1), output_shapes=[(f.K,)], output_dtypes=[mx.bfloat16])[0]
cmp("down+comb(ref act)", o2, m(x))
ones = mx.zeros((8,)); 
for r in range(2):
    oh = mx.array([1.0 if i == r else 0.0 for i in range(8)])
    o3 = fused._kB(inputs=[act_ref.reshape(8, -1), f.down.weight, f.down.scales, f.gd, experts, oh], template=[("K", f.N), ("N", f.K), ("R", 8)],
        grid=(32, f.K // 8 * 2, 1), threadgroup=(32, 2, 1), output_shapes=[(f.K,)], output_dtypes=[mx.bfloat16])[0]
    cmp(f"down route {r}", o3, full_ref.reshape(8, -1)[r])
print("w", w.reshape(-1).tolist(), "sum", w.sum().item())
