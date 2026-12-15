#!/usr/bin/env bash
# Success rate of one checkpoint (il3_eval.py): 2048 envs, 450 policy steps, gravity -9.81 from the start, VBD 10 (task
# default), substeps of the evaluation setting (cloth 8, cable 4, soft 2, allegro 8). Writes $OUT/<name>.json.
# usage: [PADS=mass] scripts/eval.sh <cloth|cable|soft|allegro> <checkpoint.pt> [name]
source "$(dirname "$0")/common.sh"
K=$1 CK=$2 NAME=${3:-eval_$(basename "$(dirname "$2")")_$(basename "$2" .pt)}
MOD=""
case $K in
  cloth)   TASK=Isaac-Lift-Cloth-Franka; SUB=8; PADS=${PADS:-mass} ;;
  cable)   TASK=Isaac-Lift-Cable-Franka; SUB=4; PADS=${PADS:-mass} ;;
  soft)    TASK=Isaac-Lift-Soft-Franka;  SUB=2; PADS=${PADS:-mass} ;;
  allegro) TASK=AC-Lift-Cloth-KukaAllegro-Train; SUB=8; PADS=task; MOD=allegro_cloth/ac_register.py ;;
  *) echo "unknown task $K"; exit 2 ;;
esac
cd "$HERE"
env $(pads_env $PADS) "$PY" il3_shape_contact_nv.py $MOD il3_eval.py --out "$OUT/$NAME.json" --steps 450 -- play \
  --rl_library rsl_rl --task $TASK --num_envs 2048 --checkpoint "$CK" env.curriculum.gravity=null \
  env.sim.physics.num_substeps=$SUB > "$OUT/$NAME.log" 2>&1
echo "rc=$? | $(python3 -c "import json;print('success %.2f%%' % (json.load(open('$OUT/$NAME.json'))['success_rate']*100))" 2>/dev/null)"
