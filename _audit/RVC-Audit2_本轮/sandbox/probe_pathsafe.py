# -*- coding: utf-8 -*-
import os, sys
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
import runtime.api as api

# output_file path traversal
for name in ["..\\..\\README.md", "..%2f..%2fREADME.md", "../../README.md", "sub/../../README.md"]:
    safe = os.path.normpath(name)
    blocked = safe.startswith("..") or os.path.isabs(safe)
    print(f"output name={name!r}: normpath={safe!r} blocked={blocked}")

# _models_path_safe
print("--- _models_path_safe ---")
for rel in ["a.pth", "../a.pth", "..\\..\\evil", "sub/ok.pth", "/abs/evil"]:
    try:
        p = api._models_path_safe(rel)
        print(f"rel={rel!r}: -> {p}")
    except Exception as e:
        print(f"rel={rel!r}: EXC {type(e).__name__} {e}")

# theme_static traversal
print("--- theme_static normpath ---")
for p in ["..\\..\\README.md", "..%2f..%2fREADME.md"]:
    safe = os.path.normpath(p)
    print(f"theme path={p!r}: normpath={safe!r} blocked={safe.startswith('..') or os.path.isabs(safe)}")
print("DONE")
