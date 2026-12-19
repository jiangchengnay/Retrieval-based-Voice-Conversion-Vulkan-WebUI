# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
from runtime.models import vits
for n in ["_DEC_BATCH_FLAG","_DEC_RESIDENT_FLAG","_DEC_ASYNC_FLAG"]:
    print(n, "=", getattr(vits, n, "MISSING"))
print("DONE")
