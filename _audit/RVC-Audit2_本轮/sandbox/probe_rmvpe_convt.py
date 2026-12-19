# -*- coding: utf-8 -*-
import os, sys, importlib
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import numpy as np
R = np.random.default_rng(0)
X = R.standard_normal((1,4,16,16)).astype(np.float32)
W = R.standard_normal((4,8,3,3)).astype(np.float32)  # [Cin,Cout,KH,KW]

def run(gpu_insert):
    os.environ["RVC_RMVPE_CONVT_GPU_INSERT"] = "1" if gpu_insert else "0"
    os.environ["RVC_RMVPE_CONV"] = "vulkan"
    import runtime.models.rmvpe as rmvpe
    importlib.reload(rmvpe)
    return rmvpe.conv_transpose2d(X, W, None, stride=(2,2), padding=(1,1), output_padding=(1,1))

y_gpu = run(True)
y_host = run(False)
d = float(np.max(np.abs(y_gpu.astype(np.float64)-y_host.astype(np.float64))))
print("rmvpe convT GPU-insert vs host maxdiff:", d)
print("shapes:", y_gpu.shape, y_host.shape)
print("DONE")
