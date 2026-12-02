"""Latency of one 'eight active experts' step on the Neural Engine via Core ML (measurement only)."""
import time, sys, numpy as np, coremltools as ct
from coremltools.converters.mil import Builder as mb
H, D, R = 2304, 1152, 8
rng = np.random.default_rng(0)
def build(n_out_up, name):
    wu = (rng.standard_normal((n_out_up, H, 1, 1)) * 0.02).astype(np.float16)
    wg = (rng.standard_normal((n_out_up, H, 1, 1)) * 0.02).astype(np.float16)
    wd = (rng.standard_normal((H, n_out_up, 1, 1)) * 0.02).astype(np.float16)
    @mb.program(input_specs=[mb.TensorSpec(shape=(1, H, 1, 1), dtype=ct.converters.mil.mil.types.fp16)], opset_version=ct.target.macOS14)
    def prog(x):
        up = mb.conv(x=x, weight=wu); gate = mb.conv(x=x, weight=wg)
        act = mb.mul(x=mb.mul(x=gate, y=mb.sigmoid(x=gate)), y=up)
        return mb.conv(x=act, weight=wd, name="out")
    return prog
def run(tag, prog, units, n=300):
    m = ct.convert(prog, convert_to="mlprogram", compute_units=units, minimum_deployment_target=ct.target.macOS14,
                   compute_precision=ct.precision.FLOAT16)
    x = {"x": rng.standard_normal((1, H, 1, 1)).astype(np.float16)}
    for _ in range(20): m.predict(x)
    t = time.perf_counter()
    for _ in range(n): m.predict(x)
    d = (time.perf_counter() - t) / n * 1e6
    dev = ""
    try:
        from coremltools.models.compute_plan import MLComputePlan
        cm = m.get_compiled_model_path()
        plan = MLComputePlan.load_from_path(cm, compute_units=units)
        fn = plan.model_structure.program.functions["main"]
        names = []
        for op in fn.block.operations:
            if op.operator_name == "conv":
                u = plan.get_compute_device_usage_for_mlprogram_operation(op)
                names.append(type(u.preferred_compute_device).__name__.replace("ML", "").replace("ComputeDevice", ""))
        dev = " conv ops placed on: " + ",".join(names)
    except Exception as e: dev = f" (placement unknown: {type(e).__name__})"
    print(f"{tag:46s} {d:8.0f} us per call{dev}", flush=True)
U = ct.ComputeUnit
tiny = build(8, "tiny")
run("tiny net (call overhead), Neural Engine", tiny, U.CPU_AND_NE)
run("tiny net (call overhead), CPU only", tiny, U.CPU_ONLY)
one = build(D, "one")
run("1 expert (8 M weights), Neural Engine", one, U.CPU_AND_NE)
eight = build(D * R, "eight")
run("8 experts (64 M weights), Neural Engine", eight, U.CPU_AND_NE)
run("8 experts (64 M weights), GPU via Core ML", eight, U.CPU_AND_GPU)
run("8 experts (64 M weights), CPU only", eight, U.CPU_ONLY)
