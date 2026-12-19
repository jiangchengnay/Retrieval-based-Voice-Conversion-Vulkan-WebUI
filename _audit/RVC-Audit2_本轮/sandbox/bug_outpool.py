# -*- coding: utf-8 -*-
import os, sys
# 默认环境（不设 RVC_OUT_NO_POOL）
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
for k in list(os.environ):
    if k.startswith("RVC_OUT"):
        del os.environ[k]
from runtime import vulkan_ops as vk
print("RVC_OUT_NO_POOL env:", os.environ.get("RVC_OUT_NO_POOL"))
print("_OUT_NO_POOL (code):", vk._OUT_NO_POOL)
print("_OUT_POOL_GE_RATIO:", vk._OUT_POOL_GE_RATIO)
print("=> pool reuse enabled:", not vk._OUT_NO_POOL)
print("DONE")
