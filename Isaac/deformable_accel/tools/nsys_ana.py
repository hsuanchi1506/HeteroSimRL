# 12/15 analysis of NSYS_*.sqlite: CPU timeline segmentation by CUDA graph launches (physics) on the main thread.
import sqlite3, sys, statistics as st
db = sys.argv[1]
c = sqlite3.connect(db)
names = dict(c.execute("select id, value from StringIds"))
# runtime API calls
rows = c.execute("select start, end, nameId, globalTid, correlationId from CUPTI_ACTIVITY_KIND_RUNTIME").fetchall()
t0 = min(r[0] for r in rows); t1 = max(r[1] for r in rows)
print(f"capture span {(t1-t0)/1e9:.2f} s, runtime calls {len(rows)}")
gl = sorted([r for r in rows if names.get(r[2], "").startswith("cudaGraphLaunch")], key=lambda r: r[0])
tids = {}
for r in gl: tids[r[3]] = tids.get(r[3], 0) + 1
print("graph launches per thread", tids)
main = max(tids, key=tids.get)
gl = [r for r in gl if r[3] == main]
gaps = [(gl[i+1][0] - gl[i][1]) / 1e6 for i in range(len(gl) - 1)]
print(f"graph launches on main thread {len(gl)}; gap between consecutive launches (ms): median {st.median(gaps):.2f}")
qs = sorted(gaps)
for p in (0.25, 0.5, 0.75, 0.8, 0.9, 0.95, 0.99): print(f"  p{int(p*100)} {qs[int(p*(len(qs)-1))]:.2f} ms")
big = [g for g in gaps if g > 200]
print(f"gaps > 200 ms: {len(big)}, total {sum(big)/1e3:.2f} s; values (s): {[round(g/1e3,2) for g in big][:40]}")
# kernel busy (union) on GPU
ks = sorted(c.execute("select start, end from CUPTI_ACTIVITY_KIND_KERNEL").fetchall())
busy = 0; cs, ce = ks[0]
for s, e in ks[1:]:
    if s > ce: busy += ce - cs; cs, ce = s, e
    else: ce = max(ce, e)
busy += ce - cs
print(f"GPU busy (union of kernels) {busy/1e9:.2f} s of {(ks[-1][1]-ks[0][0])/1e9:.2f} s kernel span")
# sync time on main thread
sy = [r for r in rows if names.get(r[2], "") == "cudaStreamSynchronize" and r[3] == main]
print(f"cudaStreamSynchronize on main thread: {len(sy)} calls, {sum(r[1]-r[0] for r in sy)/1e9:.2f} s")
# per policy step: cluster graph launches with gap < threshold
gt = sorted(c.execute("select start, end from CUPTI_ACTIVITY_KIND_GRAPH_TRACE").fetchall())
print(f"graph executions on GPU {len(gt)}: total {sum(e-s for s,e in gt)/1e9:.2f} s, median {st.median([(e-s)/1e6 for s,e in gt]):.2f} ms")
allk = sorted(ks + gt)
busy = 0; cs, ce = allk[0]
for s, e in allk[1:]:
    if s > ce: busy += ce - cs; cs, ce = s, e
    else: ce = max(ce, e)
busy += ce - cs
print(f"GPU busy (kernels + graphs) {busy/1e9:.2f} s of capture {(t1-t0)/1e9:.2f} s")
byt = {}
for r in rows:
    if names.get(r[2], "") == "cudaStreamSynchronize": byt[r[3]] = byt.get(r[3], 0) + (r[1]-r[0])
print("sync by thread (s)", {k: round(v/1e9, 2) for k, v in byt.items()})
tn = dict(c.execute("select globalTid, nameId from ThreadNames"))
print("thread names", {k: names.get(tn.get(k), "?") for k in list(byt) + [main]})
# per policy step: last graph launch of a 4-launch cluster -> first launch of next cluster
steps = []; cur = [gl[0]]
for r in gl[1:]:
    if r[0] - cur[-1][1] > 20e6: steps.append(cur); cur = [r]
    else: cur.append(r)
steps.append(cur)
print("launches per cluster", {n: sum(1 for s in steps if len(s) == n) for n in set(len(s) for s in steps)})
# map graph launch -> GPU graph execution end via correlationId
gtc = dict(((r[2]), (r[0], r[1])) for r in c.execute("select start, end, correlationId from CUPTI_ACTIVITY_KIND_GRAPH_TRACE"))
phys = []; post = []
for i in range(len(steps) - 1):
    a = steps[i][0][0]; last = steps[i][-1]
    g = gtc.get(last[4]); 
    if not g: continue
    nxt = steps[i+1][0][0]
    if nxt - a > 0.2e9: continue  # iteration boundary (learning/log/save)
    phys.append((g[1] - a) / 1e6); post.append((nxt - g[1]) / 1e6)
print(f"per policy step (within an iteration, n={len(phys)}): first physics launch -> last physics graph done on GPU median {st.median(phys):.1f} ms; then -> next step first launch median {st.median(post):.1f} ms")
