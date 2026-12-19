# -*- coding: utf-8 -*-
import os, sys, tempfile
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
from runtime import safetensors as st

d = tempfile.mkdtemp()
fails = 0

# roundtrip
tensors = {
  "a": np.arange(12, dtype=np.float32).reshape(3,4),
  "b": np.random.randn(5).astype(np.float64),
  "c": (np.random.randn(4,4)>0),
  "d": np.arange(6, dtype=np.int64),
}
p = os.path.join(d, "t.safetensors")
st.save_safetensors(p, tensors)
loaded = st.load_safetensors(p)
for k in tensors:
    if k not in loaded:
        print("MISSING", k); fails+=1; continue
    same = np.array_equal(tensors[k], loaded[k]) if tensors[k].dtype==bool else np.array_equal(tensors[k], loaded[k])
    print(f"roundtrip {k}: dtype {tensors[k].dtype}->{loaded[k].dtype} equal={same} shape {tensors[k].shape}->{loaded[k].shape}")
    if not np.array_equal(tensors[k], loaded[k]):
        fails+=1

# uint16/int16/int8/uint8 save support?
for dt in [np.int16, np.int8, np.uint8, np.float16]:
    try:
        p2 = os.path.join(d, f"t_{dt.__name__}.safetensors")
        st.save_safetensors(p2, {"x": np.zeros(4, dtype=dt)})
        r = st.load_safetensors(p2)["x"]
        print(f"save {dt.__name__}: OK dtype->{r.dtype}")
    except Exception as e:
        print(f"save {dt.__name__}: EXC {type(e).__name__}: {e}")

# BF16 decode correctness vs manual
raw = np.array([0x3F80, 0xBF80, 0x0000], dtype=np.uint16).tobytes()  # 1.0, -1.0, 0
# build a fake safetensors with BF16
import json
head = {"x": {"dtype":"BF16","shape":[3],"data_offsets":[0,6]}}
h = json.dumps(head).encode()
p3 = os.path.join(d, "bf16.safetensors")
with open(p3,"wb") as f:
    f.write(np.uint64(len(h)).tobytes()); f.write(h); f.write(raw)
arr = st.load_safetensors(p3)["x"]
print("BF16 decode [1.0,-1.0,0]:", arr, "expected [1.0,-1.0,0.0]")
if not np.allclose(arr, [1.0,-1.0,0.0]):
    print("  BF16 BUG"); fails+=1
print("fails=", fails, "DONE")
