#!/usr/bin/env bash
# Does the gravity patch (il3_grav_patch.py) change the physics? Cable, 16 envs, fixed action sequence (il3_physcmp.py),
# 300 policy steps, 1 s episodes so several resets happen. A = original, B = original again (GPU nondeterminism
# baseline), P = IL3_GRAV_MODE=patch. Then compares A-B and A-P step by step (tools/physcmp_cmp.py).
# usage: scripts/physcmp.sh
source "$(dirname "$0")/common.sh"
cd "$HERE"
for run in A B P; do
  m=""; [ $run = P ] && m=patch
  env $(pads_env mass) IL3_GRAV_MODE=$m PHYSCMP_OUT="$OUT/physcmp_$run.npz" PHYSCMP_STEPS=300 \
    "$PY" il3_shape_contact_nv.py il3_grav_patch.py il3_physcmp.py il3_contact_knobs.py il3_listidx.py \
    --probe "$OUT/physcmp_$run.json" train --rl_library rsl_rl --task Isaac-Lift-Cable-Franka --num_envs 16 \
    --max_iterations 1 --seed 46 --run_name PHYSCMP_$run env.sim.physics.num_substeps=4 \
    env.sim.physics.default_shape_cfg.gap=0.002 env.episode_length_s=1.0 > "$OUT/physcmp_$run.log" 2>&1
  echo "$run rc=$? | $(grep 'IL3_PHYSCMP' "$OUT/physcmp_$run.log" | tail -1)"
done
"$PY" tools/physcmp_cmp.py "$OUT/physcmp_A.npz" "$OUT/physcmp_B.npz" "$OUT/physcmp_P.npz"
