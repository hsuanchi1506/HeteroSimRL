"""Diagnosis only, v2 (adds inventory + exact projection selection) (2026-12-15, README "patch 漏掉別的更新嗎"): after every SolverCoupled.notify_model_changed, find which
projected attributes a full _refresh_model_view_overrides would still change.

Load after il3_grav_patch.py in the chain. At each notification it snapshots every ONCE/WORLD attribute of every entry
view (the set MODEL_PROPERTIES re-projects), calls the notification that is installed (original or patch), snapshots
again, then (patch mode only) runs the original full projection and snapshots a third time. It prints the attributes
changed by the notification and, for patch mode, the ones the full projection would still have changed ("missed").
In patch mode this makes the run behave like the original afterwards, so it is only for this check.
"""

import os
import runpy
import sys

import numpy as np

ST = {"calls": 0, "missed": {}, "changed": {}, "inventory": False}


def _inventory(self, flags):
    """Once: list every attribute the full MODEL_PROPERTIES projection touches, per entry, with whether the view
    holds the same memory as the model array (then nothing can go stale) and whether view == projected model now."""
    freq = self.model.AttributeFrequency
    fi = int(flags)
    for name, entry in self._entries.items():
        rows = []
        for a in self._attribute_projections:
            if not self._attribute_matches_model_flags(a, fi):
                continue
            if entry.attribute_projections.get(a.frequency) is None:
                continue
            v = self._view_attribute_value(entry.view, a.name)
            m = self._model_attribute_value(a.name)
            if v is None or m is None:
                rows.append(f"{a.name}[{a.frequency}](none)")
                continue
            same = (getattr(v, "ptr", None) is not None and getattr(v, "ptr", None) == getattr(m, "ptr", None))
            rows.append(f"{a.name}[{getattr(a.frequency, 'name', a.frequency)}]{'=alias' if same else ''}")
        print(f"IL3_GRAV_DIFF inventory entry {name}: {len(rows)} attributes: {rows}", flush=True)


def _snap(self, fi=None):
    from newton import ModelFlags
    fi = int(ModelFlags.MODEL_PROPERTIES) if fi is None else fi
    out = {}
    for name, entry in self._entries.items():
        for a in self._attribute_projections:
            if not self._attribute_matches_model_flags(a, fi) or entry.attribute_projections.get(a.frequency) is None:
                continue
            try:
                v = self._view_attribute_value(entry.view, a.name)
            except Exception:  # noqa: BLE001
                continue
            if v is None:
                continue
            try:
                arr = v.numpy().copy() if hasattr(v, "numpy") else np.array(v, copy=True)
            except Exception:  # noqa: BLE001
                continue
            out[(name, a.name)] = arr
    return out


def _diff(a, b):
    names = []
    for k in sorted(set(a) | set(b)):
        if k not in a or k not in b:
            names.append(f"{k[0]}:{k[1]}(added/removed)")
            continue
        x, y = a[k], b[k]
        if x.shape != y.shape or not np.array_equal(x, y, equal_nan=True):
            n = int((x != y).sum()) if x.shape == y.shape else -1
            names.append(f"{k[0]}:{k[1]}({n})")
    return names


def install():
    from newton import ModelFlags
    from newton._src.solvers.coupled.solver_coupled import SolverCoupled

    inner = SolverCoupled.notify_model_changed
    mode = os.environ.get("IL3_GRAV_MODE", "")

    def notify_diff(self, flags):
        if not ST["inventory"]:
            ST["inventory"] = True
            _inventory(self, flags)
        s0 = _snap(self)
        if ST["calls"] == 0:
            print(f"IL3_GRAV_DIFF snapshot holds {len(s0)} arrays", flush=True)
        out = inner(self, flags)
        s1 = _snap(self)
        ST["calls"] += 1
        ch = _diff(s0, s1)
        for c in ch:
            ST["changed"][c.split("(")[0]] = ST["changed"].get(c.split("(")[0], 0) + 1
        missed = []
        if mode == "patch":
            self._refresh_model_view_overrides(int(flags))
            s2 = _snap(self)
            missed = _diff(s1, s2)
            for c in missed:
                ST["missed"][c.split("(")[0]] = ST["missed"].get(c.split("(")[0], 0) + 1
        if ST["calls"] <= 30 or missed:
            print(f"IL3_GRAV_DIFF call {ST['calls']} flags {int(flags)} | changed by notification: {ch} | "
                  f"missed by patch: {missed}", flush=True)
        return out

    SolverCoupled.notify_model_changed = notify_diff
    print(f"IL3_GRAV_DIFF installed (mode {mode or 'off'})", flush=True)


import rsl_rl.runners.on_policy_runner as _opr  # noqa: E402
import rsl_rl.utils.logger as _rl  # noqa: E402

_init = _opr.OnPolicyRunner.__init__


def _init2(self, *a, **k):
    out = _init(self, *a, **k)  # il3_grav_patch installs inside this call
    install()
    return out


_opr.OnPolicyRunner.__init__ = _init2
_log = _rl.Logger.log


def _log2(self, it, *a, **k):
    print(f"IL3_GRAV_DIFF it {it} calls {ST['calls']} changed {ST['changed']} missed {ST['missed']}", flush=True)
    return _log(self, it, *a, **k)


_rl.Logger.log = _log2

if __name__ == "__main__":
    script = os.path.join(os.path.dirname(os.path.abspath(__file__)), sys.argv[1])
    sys.argv = [script] + sys.argv[2:]
    runpy.run_path(script, run_name="__main__")
