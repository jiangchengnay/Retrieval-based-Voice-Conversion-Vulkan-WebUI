# -*- coding: utf-8 -*-
import os, sys, importlib
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np

# fixed inputs
R = np.random.default_rng(123)
INPUTS = {
  "x1": R.standard_normal((4,16,64)).astype(np.float32),
  "w1": R.standard_normal((16,16,5)).astype(np.float32),
  "b1": R.standard_normal((16,)).astype(np.float32),
  "wt": R.standard_normal((16,16,4)).astype(np.float32),
  "x2": R.standard_normal((2,8,24,24)).astype(np.float32),
  "w2": R.standard_normal((16,8,3,3)).astype(np.float32),
  "A": R.standard_normal((128,256)).astype(np.float32),
  "B": R.standard_normal((256,64)).astype(np.float32),
  "g": R.standard_normal((24,)).astype(np.float32),
  "be": R.standard_normal((24,)).astype(np.float32),
}

def run(vk):
    I = INPUTS
    outs = {}
    outs["conv1d"] = vk.conv1d(I["x1"], I["w1"], I["b1"], 1, 2, 1)
    outs["conv_t1d"] = vk.conv_transpose1d(I["x1"], I["wt"], I["b1"], 2, 1, 1, 1)
    outs["conv2d"] = vk.conv2d(I["x2"], I["w2"], I["b1"][:16], 1, 1)
    outs["matmul"] = vk.matmul(I["A"], I["B"])
    outs["layernorm"] = vk.layer_norm(I["x2"].reshape(2*8*24,24), I["g"], I["be"])
    return outs

# pool ON
os.environ["RVC_OUT_NO_POOL"] = "0"
import runtime.vulkan_ops as vk
importlib.reload(vk)
# dirty pool
vk.get_context().clear_pool()
_ = vk.conv1d(INPUTS["x1"], INPUTS["w1"], None, 1, 2, 1)
on = run(vk)

# pool OFF
os.environ["RVC_OUT_NO_POOL"] = "1"
importlib.reload(vk)
vk.get_context().clear_pool()
off = run(vk)

for k in on:
    d = float(np.max(np.abs(on[k].astype(np.float64) - off[k].astype(np.float64))))
    print(f"{k}: pool-on vs pool-off maxdiff = {d:.3e}  {'DIFF!' if d>1e-4 else 'ok'}")
print("DONE")
