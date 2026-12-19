# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
# Config singleton + argv handling
import sys as _s
_s.argv = ["prog", "--port", "9999", "--unknownflag", "x", "positional"]
from runtime.native_config import Config
c = Config()
print("port from argv:", c.listen_port, "(expect 9999)")
print("device:", c.device, "dtype:", c.dtype, "x_pad:", c.x_pad)
# singleton
c2 = Config()
print("singleton same:", c is c2)
# x_pad config
print("x_pad/x_query/x_center/x_max:", c.x_pad, c.x_query, c.x_center, c.x_max)
print("DONE")
