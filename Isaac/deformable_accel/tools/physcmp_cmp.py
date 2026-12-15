"""Compare physcmp runs step by step: A vs B (same settings twice) and A vs patch. Positions only (body_q[:, :3])."""
import sys
import numpy as np

a, b, p = (np.load(f) for f in sys.argv[1:4])
def d(x, y, key):
    u, v = x[key], y[key]
    if key == "body_q":
        u, v = u[..., :3], v[..., :3]
    if u.size == 0:
        return None
    e = np.linalg.norm(u - v, axis=-1)  # steps x items, metres
    return e.max(axis=1), e.mean(axis=1)
print("resets per run:", [int(x["done"].sum()) for x in (a, b, p)], "| done identical A/B:", bool((a["done"] == b["done"]).all()),
      "A/patch:", bool((a["done"] == p["done"]).all()))
for key in ("body_q", "particle_q"):
    ab, ap = d(a, b, key), d(a, p, key)
    if ab is None:
        print(key, "empty"); continue
    print(f"{key} shape {a[key].shape}; distance in mm")
    print("step | A-B max | A-B mean | A-patch max | A-patch mean")
    T = len(ab[0])
    for t in sorted(set([0, 1, 2, 4, 9, 19, 29, 49, 74, 99, 149, 199, 249, T - 1])):
        if t < T:
            print(f"{t+1} | {ab[0][t]*1e3:.4g} | {ab[1][t]*1e3:.4g} | {ap[0][t]*1e3:.4g} | {ap[1][t]*1e3:.4g}")
    fz = lambda e: next((i + 1 for i, v in enumerate(e) if v > 0), None)
    print(f"first step with any difference: A-B {fz(ab[0])}, A-patch {fz(ap[0])}")
    print(f"mean over all steps (mm): A-B max {ab[0].mean()*1e3:.4g} mean {ab[1].mean()*1e3:.4g} | "
          f"A-patch max {ap[0].mean()*1e3:.4g} mean {ap[1].mean()*1e3:.4g}")
