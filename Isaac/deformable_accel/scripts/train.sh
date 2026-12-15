#!/usr/bin/env bash
# PPO training (rsl_rl) of one preset. Reference = the task as built; accel = the cheaper settings.
# GRAV=patch|skip adds il3_grav_patch.py (cheaper handling of the gravity model change, see that file).
# usage: [PADS=task|mass|n5458] [ITERS=801] [GRAV=patch|skip] scripts/train.sh <preset> <seed> [extra hydra overrides...]
# presets: cloth-ref cloth-accel cable-ref cable-accel soft-ref soft-accel allegro-ref allegro-accel
source "$(dirname "$0")/common.sh"
P=$1 SEED=$2; shift 2
ITERS=${ITERS:-801}
KNOB="" EXTRA_MOD="" OVR=""
case $P in
  cloth-ref)     TASK=Isaac-Lift-Cloth-Franka; N=2048; SUB=2; LAD=10; PADS=${PADS:-task} ;;
  cloth-accel)   TASK=Isaac-Lift-Cloth-Franka; N=2048; SUB=2; LAD=3,5,10; PADS=${PADS:-mass}; KNOB="IL3_FULLSURF_KEEP=finger_pad" ;;
  cable-ref)     TASK=Isaac-Lift-Cable-Franka; N=8192; SUB=4; LAD=10; PADS=${PADS:-task} ;;
  cable-accel)   TASK=Isaac-Lift-Cable-Franka; N=8192; SUB=4; LAD=3; PADS=${PADS:-mass}; OVR="env.sim.physics.default_shape_cfg.gap=0.002" ;;
  soft-ref)      TASK=Isaac-Lift-Soft-Franka; N=2048; SUB=2; LAD=10; PADS=${PADS:-task} ;;
  soft-accel)    TASK=Isaac-Lift-Soft-Franka; N=2048; SUB=2; LAD=3; PADS=${PADS:-mass}; KNOB="IL3_COLLIDE_INTERVAL=2"; EXTRA_MOD=il3_soft_knobs.py ;;
  allegro-ref)   TASK=AC-Lift-Cloth-KukaAllegro-Train; N=2048; SUB=2; LAD=10; PADS=task; EXTRA_MOD=allegro_cloth/ac_register.py ;;
  allegro-accel) TASK=AC-Lift-Cloth-KukaAllegro-Train; N=2048; SUB=2; LAD=3,5,10; PADS=task; KNOB="IL3_FULLSURF_KEEP=$ALLEGRO_KEEP"; EXTRA_MOD=allegro_cloth/ac_register.py ;;
  *) echo "unknown preset $P"; exit 2 ;;
esac
NAME=${NAME:-${P}_s$SEED}
cd "$HERE"   # Isaac Lab writes checkpoints to ./logs/rsl_rl/... (git-ignored)
echo "[$(date '+%F %T')] train $NAME | $TASK $N envs, $SUB substeps, VBD ladder $LAD, pads $PADS $KNOB $OVR"
GP=""; [ -n "${GRAV:-}" ] && GP=il3_grav_patch.py
env $(pads_env $PADS) $AF_RULE IL3_AF_LADDER=$LAD $KNOB ${GRAV:+IL3_GRAV_MODE=$GRAV} \
  "$PY" il3_shape_contact_nv.py $GP il3_auto_fidelity4.py il3_contact_knobs.py $EXTRA_MOD il3_listidx.py \
  --probe "$OUT/$NAME.json" train --rl_library rsl_rl --task $TASK --num_envs $N --max_iterations $ITERS \
  --seed $SEED --run_name $NAME env.sim.physics.num_substeps=$SUB $OVR "$@" > "$OUT/$NAME.log" 2>&1
echo "[$(date '+%F %T')] rc=$? log $OUT/$NAME.log"
