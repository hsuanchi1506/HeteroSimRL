"""2026-12-12: README 7.3 score. Iterations to first official eval >= 95% and empty-card cost, accelerated vs control.
Per-iteration seconds below were measured on one RTX 6000 Ada (empty card).
Usage: RUN_DIR=<folder with the training logs and eval json files> python3 act_cost.py"""
import json
import os
import re

A = os.path.expanduser(os.environ.get("RUN_DIR", "runs/allegro_cloth"))
SEC = {3: 1.29, 5: 1.53, 10: 2.26}  # accelerated (tip + palm full-surface)
SEC_CTL = 3.02  # control (all full-surface), VBD 10
ITS = [100, 200, 300, 350, 400, 450, 500, 550, 600, 650, 700, 750, 800]


def curve(name):
    out = {}
    for it in ITS:
        f = f"{A}/E_{name}_{it}.json"
        if os.path.exists(f):
            out[it] = json.load(open(f))["success_rate"]
    return out


def first95(c):
    for it in ITS:
        if c.get(it, 0) >= 0.95:
            return it
    return None


def switches(name):
    t = open(f"{A}/{name}.log").read()
    return [int(m) for m in re.findall(r'IL3_AF_SWITCH \{"iteration": (\d+)', t)]


def acc_cost(name, n):
    sw = switches(name)  # [3->5, 5->10]
    b = [0] + sw + [10**9]
    levels = [3, 5, 10]
    return sum(max(0, min(n, b[i + 1]) - b[i]) * SEC[levels[i]] for i in range(3))


rat = []
for s in (45, 46, 47):
    a, c = f"ACT_cloth_s{s}", f"ACT_cloth_c{s}"
    ca, cc = curve(a), curve(c)
    fa, fc = first95(ca), first95(cc)
    costa = acc_cost(a, fa) if fa else None
    if fc:
        costc, lo = fc * SEC_CTL, ""
    elif cc.get(800) is not None:
        costc, lo = 800 * SEC_CTL, ">="
    else:
        costc, lo = None, ""
    r = (costc / costa) if (costa and costc) else None
    if r:
        rat.append(r)
    print(f"seed {s}: acc first95 {fa} cost {costa and round(costa)} s (switches {switches(a)}) | ctl first95 {fc} "
          f"cost {lo}{costc and round(costc)} s | ratio {lo}{r and round(r, 2)}")
    print("   acc " + " ".join(f"{k}:{100*v:.1f}" for k, v in ca.items()))
    print("   ctl " + " ".join(f"{k}:{100*v:.1f}" for k, v in cc.items()))
if rat:
    print("median ratio", round(sorted(rat)[len(rat) // 2], 2))

# 2026-12-13 (README 9): 2x2 table. Seconds per iteration on an empty card for each (contact setting, VBD iterations).
# SEC_ALL[3], SEC_ALL[5] are filled in from timing/fact_timing.log (ctl_v3, ctl_v5) after the timing run.
SEC_ALL = {3: None, 5: None, 10: SEC_CTL}
try:
    for line in open(f"{A}/timing/fact_timing.log"):
        m = re.search(r"AFTER ctl_v(\d+) .*median it \(after 5\) ([\d.]+) s", line)
        if m:
            SEC_ALL[int(m.group(1))] = float(m.group(2))
except FileNotFoundError:
    pass


def ladder_cost(name, n, sec, ladder):
    if not os.path.exists(f"{A}/{name}.log"):
        return None
    sw = switches(name)
    b = [0] + sw + [10**9]
    levels = [3, 5, 10][:len(sw) + 1] if ladder else [10]
    if name[len("ACT_cloth_"):][0] in "YZ":  # README 15: one level, VBD 2 or VBD 1
        levels = [2 if name[len("ACT_cloth_")] == "Y" else 1]
    b = b[:len(levels)] + [10**9]
    if any(sec.get(v) is None for v in levels):
        return None
    return sum(max(0, min(n, b[i + 1]) - b[i]) * sec[levels[i]] for i in range(len(levels)))


# 2026-12-14 README 15: tip+palm at VBD 2 / 1. Clean empty-card timing from timing/v12_clean_timing.log if it exists;
# otherwise the pre-registered fallback: straight-line extension of the clean 12/12 table (1.17 / 1.05 s).
SEC12 = {2: 1.17, 1: 1.05}
SEC12_SRC = "fallback: straight line from 12/12 VBD 3/5/10"
try:
    for line in open(f"{A}/timing/v12_clean_timing.log"):
        m = re.search(r"AFTER acc_v(\d+) .*median it \(after 5\) ([\d.]+) s", line)
        if m:
            SEC12[int(m.group(1))] = float(m.group(2))
            SEC12_SRC = "clean timing timing/v12_clean_timing.log"
except FileNotFoundError:
    pass
print("VBD 2 / 1 s/iteration", SEC12, "from", SEC12_SRC)


print("\n2x2 (README 9). empty-card s/iteration: tip+palm", SEC, "| all full-surface", SEC_ALL)
GROUPS = [("accelerated (tip+palm, ladder)", "s", SEC), ("L-only (all, ladder)", "L", SEC_ALL),
          ("K-only (tip+palm, VBD 10)", "K", SEC), ("control (all, VBD 10)", "c", SEC_ALL),
          # 2026-12-13 README 11: accelerated with WINDOW 200 / switch only on success (cap 400, 550)
          ("W200 (tip+palm, ladder, WINDOW 200)", "W", SEC), ("U-only (tip+palm, ladder, success only)", "U", SEC),
          # 2026-12-13 README 13: VBD 3 for the whole run (IL3_AF_LADDER=3), seeds 45-50
          ("V3-only (tip+palm, VBD 3 only)", "V", SEC),
          # 2026-12-14 README 15: VBD 2 / VBD 1 for the whole run; s/iteration from timing/v12_timing.log
          ("V2-only (tip+palm, VBD 2 only)", "Y", SEC12), ("V1-only (tip+palm, VBD 1 only)", "Z", SEC12)]
def med(v):
    v = sorted(v)
    return None if not v else (v[len(v) // 2] if len(v) % 2 else (v[len(v) // 2 - 1] + v[len(v) // 2]) / 2)


for label, p, sec in GROUPS:
    cs, row, cs3 = [], [], []
    for s in ((45, 46, 47, 48, 49, 50) if p in "scVYZ" else (45, 46, 47)):
        n = f"ACT_cloth_{p}{s}"
        c = curve(n)
        f = first95(c)
        last = max(c) if c else None
        if f:
            cost, lo = ladder_cost(n, f, sec, p in 'sLWUVYZ'), ""
        elif last == 800:
            cost, lo = ladder_cost(n, 800, sec, p in 'sLWUVYZ'), ">="
        else:
            cost, lo = None, "?"
        if cost is not None:
            cs.append(cost)
            if s <= 47:
                cs3.append(cost)
        row.append(f"s{s}: first95 {f} cost {lo}{cost and round(cost)} switches {switches(n) if os.path.exists(f'{A}/{n}.log') else '-'}")
        row.append("      " + " ".join(f"{k}:{100*v:.1f}" for k, v in c.items()))
    m3, m6 = med(cs3), med(cs)
    print(f"{label}: median cost seeds 45-47 {m3 and round(m3)} s (n={len(cs3)}) | all seeds {m6 and round(m6)} s (n={len(cs)})")
    print("   " + "\n   ".join(row))
