"""Where does the screwing leg of a recorded env jump between frames (2026-10-20)? Uses fixture_figs.py's loaders and
its default recording (envs 7 and 11 are screwing envs there).

    python leg_jump.py [RECORDING.npz]
"""
import sys

import numpy as np

sys.argv = ["x", "diag"] + sys.argv[1:2]  # fixture_figs reads its recording from argv[2]
import fixture_figs as ff  # noqa: E402

z, meta = ff.z, ff.meta
times = z["time"]
for e in (7, 11):
    T = len(times)
    P = np.array([ff.leg_in_fixture(t, e)[1] for t in range(T)])
    d = np.linalg.norm(np.diff(P, axis=0), axis=1)
    prog = z["progress"][:, e].astype(int) if "progress" in z.files else z["success"][:, e].astype(int)
    print(f"env {e}: start {np.round(P[0], 3)}, median move per frame {np.median(d) * 1000:.1f} mm")
    for i in sorted(np.argsort(-d)[:6]):
        print(f"  {times[i]:5.2f} -> {times[i + 1]:5.2f} s: {d[i] * 1000:6.1f} mm, "
              f"{np.round(P[i], 3)} -> {np.round(P[i + 1], 3)}, flag {prog[i]} -> {prog[i + 1]}")
    drops = np.nonzero(np.diff(prog) < 0)[0]
    print("  flag drops at", [round(float(times[j + 1]), 2) for j in drops])
    i = int(np.argmax(d))
    print("  around the biggest jump:")
    for j in range(max(0, i - 4), min(T, i + 5)):
        print(f"    {times[j]:5.2f} s  {np.round(P[j] * 1000, 1)} mm")

# env 7, 1.5-4.5 s: how the leg leaves the tray (fixture frame, mm; speed in m/s)
e = 7
P = np.array([ff.leg_in_fixture(t, e)[1] for t in range(len(times))])
for j in range(0, 48, 1):
    v = np.linalg.norm(P[j + 1] - P[j]) / (times[j + 1] - times[j])
    print(f"  {times[j]:5.2f} s  {np.round(P[j] * 1000, 0)}  {v:4.2f} m/s")
