# -*- coding: utf-8 -*-
import os, sys
os.environ.setdefault("RVC_BACKEND","vulkan")
sys.path.insert(0, r"E:\valkyr-api-python\projects\rvc-vulkan")
# gui_flet imports flet; test only the action registry logic headlessly if possible
try:
    from runtime import gui_flet
    print("ACTIONS:", sorted(gui_flet.ACTIONS.keys()))
    # run_action on health (no flet dependency in call)
    r = gui_flet.run_action("health")
    print("health:", r)
    r = gui_flet.run_action("list_models")
    print("list_models count:", len(r))
    r = gui_flet.run_action("list_files")
    print("list_files keys:", list(r.keys()))
    # unknown action
    try:
        gui_flet.run_action("nope")
        print("unknown action: NOT rejected (BAD)")
    except KeyError as e:
        print("unknown action rejected OK")
except ImportError as e:
    print("gui_flet import failed (flet not installed?):", e)
except Exception as e:
    import traceback; traceback.print_exc()
    print("EXC:", type(e).__name__, e)
print("DONE")
