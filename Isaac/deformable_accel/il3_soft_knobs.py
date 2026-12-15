"""12/08: soft-body solver knobs found in docs_check_soft.md, for timing and training-only tests.
- IL3_VBD_TILE=0: SolverVBD(particle_enable_tile_solve=False) (Newton default True; Isaac Lab VBDSolverCfg has no field for it).
  Same model, only the elasticity kernel changes (solve_elasticity instead of the tile version); float summation order differs.
- IL3_COLLIDE_INTERVAL=<n>: proxy collision refresh interval (CouplerProxyMappingCfg.collide_interval, Lift-Soft sets 1).
  Isaac Lab VBD tuning page: "cheaper but slightly staler proxy contacts". Changes the physics.
Prints IL3_SOFTKNOB lines when a knob is applied. Chain: ... il3_soft_knobs.py <next script> ...
"""
import os
import runpy
import sys

TILE = os.environ.get("IL3_VBD_TILE", "")
CI = os.environ.get("IL3_COLLIDE_INTERVAL", "")

if TILE in ("0", "1"):
    from newton._src.solvers.vbd import solver_vbd as sv

    _vi = sv.SolverVBD.__init__

    def vi(self, *a, **k):
        k["particle_enable_tile_solve"] = TILE == "1"
        print(f"IL3_SOFTKNOB particle_enable_tile_solve={k['particle_enable_tile_solve']}", flush=True)
        _vi(self, *a, **k)

    sv.SolverVBD.__init__ = vi

if CI:
    from newton._src.solvers.coupled import solver_coupled_proxy as cp

    _pi = cp._ProxyCollisionConfig.__init__

    def pi(self, *a, **k):
        _pi(self, *a, **k)
        print(f"IL3_SOFTKNOB collide_interval {self.collide_interval} -> {int(CI)} ({self.src_name}->{self.dst_name})", flush=True)
        self.collide_interval = int(CI)

    cp._ProxyCollisionConfig.__init__ = pi

if __name__ == "__main__":
    here = os.path.dirname(os.path.abspath(__file__))
    sys.path.insert(0, here)
    rest = sys.argv[1:]
    script = os.path.join(here, rest[0])
    sys.argv = [script] + rest[1:]
    runpy.run_path(script, run_name="__main__")
