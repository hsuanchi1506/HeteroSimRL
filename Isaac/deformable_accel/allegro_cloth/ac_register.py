"""Chain link (2026-12-11): import our Kuka-Allegro cloth task configs (gym registration), then run the next script.

    python il3_shape_contact_nv.py il3_auto_fidelity4.py il3_contact_knobs.py allegro_cloth/ac_register.py il3_listidx.py ...

The next script is looked up in ~/cloth (the folder above this file), like the other il3_* chain links.
"""
import os
import runpy
import sys

here = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, here)
import act_env_cfg  # noqa: E402,F401  (registers AC-Lift-Cloth-KukaAllegro-Train and AC-Lift-Cloth-KukaAllegro)

if __name__ == "__main__":
    up = os.path.dirname(here)
    sys.path.insert(0, up)
    rest = sys.argv[1:]
    script = os.path.join(up, rest[0])
    sys.argv = [script] + rest[1:]
    runpy.run_path(script, run_name="__main__")
