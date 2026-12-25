#!/usr/bin/env bash
# Per-iteration wall time of PPO training at a fixed VBD iteration count, continuing from a checkpoint (run it on an
# otherwise empty GPU). Prints the median "Iteration time" after the first 5 iterations.
# usage: [PADS=..] [KEEP=<IL3_FULLSURF_KEEP list>] [SUB=2] [N=2048] scripts/timing.sh <task id> <vbd iters> <checkpoint.pt> [name]
#   e.g. KEEP=finger_pad PADS=mass scripts/timing.sh Isaac-Lift-Cloth-Franka 3 logs/.../model_400.pt
#   NSYS=1 also records 40 s of Nsight Systems with NVTX ranges (il3_nvtx.py) after a 240 s delay; analyse with
#   python tools/nsys_ana.py <file>.sqlite
# Gravity: the train line below does NOT pass env.curriculum.gravity=null. Resuming from a checkpoint restarts the
#   gravity curriculum at -0.0001, so the 31 timed iterations run at about -0.14 to -0.73 m/s^2 (2026-12-16 gravity
#   audit). For full-gravity timing, append env.curriculum.gravity=null after env.sim.physics.num_substeps=... below.
source "$(dirname "$0")/common.sh"
TASK=$1 IT=$2 CK=$3 NAME=${4:-time_$(echo $1 | tr 'A-Z' 'a-z')_v$2}
MOD=""; case $TASK in AC-*) MOD=allegro_cloth/ac_register.py ;; esac
cd "$HERE"
PRE=""; NV=""
if [ "${NSYS:-0}" = 1 ]; then
  PRE="nsys profile -o $OUT/$NAME -t cuda,nvtx --cuda-graph-trace=graph --delay=240 --duration=40 --export=sqlite"; NV=il3_nvtx.py
fi
env $(pads_env ${PADS:-task}) IL3_VBD_ITERS=$IT ${KEEP:+IL3_FULLSURF_KEEP=$KEEP} $PRE "$PY" il3_shape_contact_nv.py $NV \
  il3_contact_knobs.py $MOD il3_listidx.py train --rl_library rsl_rl --task $TASK --num_envs ${N:-2048} --max_iterations 31 \
  --seed 45 --run_name $NAME --checkpoint "$CK" env.sim.physics.num_substeps=${SUB:-2} > "$OUT/$NAME.log" 2>&1
echo "rc=$? | median iteration s: $(grep 'Iteration time' "$OUT/$NAME.log" | awk 'NR>5{print $3}' | sed 's/s//' | sort -n | awk '{a[NR]=$1} END{print a[int((NR+1)/2)]}')"
