#!/usr/bin/env bash
# Meeting 2026-10-14 TODO4 / 4.5: why a Hetero Play2Perfect step is slow, and the fixture-cylinder diagnosis.
# The commands behind README.md, one step per argument:
#
#   bash run.sh profile | drop | prism | eval | record | analyse
#
# profile..record need Play2Perfect's env (Isaac Lab 2.3.2.post1) and the GPU, and run from the play2perfect folder;
# analyse needs only numpy, mujoco (EGL), imageio-ffmpeg and pillow. Collision changes (drop, prism) are for
# diagnosis only: training keeps the official scene.
#
#   CK     trained Hetero checkpoint (README: p2p_hetero, light/ep010000.pth)
#   SCREW  released screwing policy widened for the task one-hot (eval only):
#          cd Isaac && python -m hetero_p2p.checkpoint_utils ~/play2perfect/pretrained_assembly/screwing/model.pth \
#              ~/runs/p2p_ckpt/assembly_screwing_onehot4.pth --n_new 4
#   OUT    output directory (default ~/runs/screw_contact)
#   PY     python of Play2Perfect's env; RENDER_PY python of the render env (both default: python)
set -euo pipefail
ISAAC=$(cd "$(dirname "$0")/../.." && pwd)
S=$ISAAC/scripts
C=$S/screw_contact
P2P=${P2P_ROOT:-$HOME/play2perfect}
PY=${PY:-python}
RPY=${RENDER_PY:-python}
CK=${CK:-$HOME/runs/p2p_train/0_p2p_hetero/light/ep010000.pth}
SCREW=${SCREW:-$HOME/runs/p2p_ckpt/assembly_screwing_onehot4.pth}
OUT=${OUT:-$HOME/runs/screw_contact}
export OMNI_KIT_ACCEPT_EULA=YES PYTHONUNBUFFERED=1 MUJOCO_GL=${MUJOCO_GL:-egl}
mkdir -p "$OUT"

case "${1:-}" in
profile)  # GPU kernels per task mix, 12,288 envs: all tight / all beam2 / all beam1 / 1/16 screwing / hetero / all screwing
  cd "$P2P"
  $PY "$S/profile_p2p.py" --headless --checkpoint "$CK" --out "$OUT/profile" > "$OUT/profile.log" 2>&1 ;;
drop)  # remove one collision at a time (1/16 screwing): leg thread, fixture threaded hole, the 3 fixture cylinders
  cd "$P2P"
  for spec in leg_thread:object:square_table_leg4_thread hole_detail:hole:one_leg_hole_detail \
              hole_cylinders:hole:hole_inact; do
    name=${spec%%:*}
    $PY "$S/profile_p2p.py" --headless --checkpoint "$CK" --out "$OUT/drop/$name" --drop_collision "${spec#*:}" \
      --configs screw_1_16:15,0,0,1 > "$OUT/drop_$name.log" 2>&1
  done ;;
prism)  # the 3 cylinders as 24-sided convex prisms of the same size
  cd "$P2P"
  $PY "$S/profile_p2p.py" --headless --checkpoint "$CK" --out "$OUT/profile_prism" --cylinders_as_mesh \
    --configs screw_1_16:15,0,0,1 hetero:1,1,1,1 homo_screw:0,0,0,1 > "$OUT/profile_prism.log" 2>&1 ;;
eval)  # the released screwing policy, official offline evaluation (1,024 envs per task), official scene vs prisms
  cd "$P2P"
  $PY "$S/eval_p2p.py" --headless --checkpoint "$SCREW" --out "$OUT/eval_screw_base.json" > "$OUT/eval_base.log" 2>&1
  $PY "$S/eval_p2p.py" --headless --checkpoint "$SCREW" --out "$OUT/eval_screw_prism.json" --cylinders_as_mesh \
    > "$OUT/eval_prism.log" 2>&1 ;;
record)  # poses only (no drawing): 3 envs per task for the figures, 64 per task for the sink test; same seed
  cd "$P2P"
  $PY "$S/record_video_p2p.py" --headless --checkpoint "$CK" --per_task 3 --seconds 20 --seed 0 \
    --out "$OUT/fig_rec" > "$OUT/fig_rec.log" 2>&1
  for v in orig prism; do
    extra=""; [ $v = prism ] && extra="--cylinders_as_mesh"
    $PY "$S/record_video_p2p.py" --headless --checkpoint "$CK" --per_task 64 --seconds 20 --seed 0 $extra \
      --out "$OUT/sink_$v" > "$OUT/sink_$v.log" 2>&1
  done ;;
analyse)  # numbers of README.md's sink test, figures and the side-by-side video (env 51)
  O=$OUT/sink_orig.npz P=$OUT/sink_prism.npz
  $RPY "$C/sink_depth.py" "$O" "$P"
  $RPY "$C/touch_count.py" "$O" "$P"
  $RPY "$C/sink_onset.py" "$O"
  $RPY "$C/sink_series.py" "$O" "$P" "$OUT/sink_series.json"
  $RPY "$C/sink_video.py" "$O" "$P" 51 4 "$OUT/side_env51.mp4"
  $RPY "$C/fixture_figs.py" diag "$OUT/fig_rec.npz" "$OUT/figs"
  $RPY "$C/fixture_figs.py" stills "$OUT/fig_rec.npz" "$OUT/figs"
  $RPY "$C/fixture_figs.py" video "$OUT/fig_rec.npz" "$OUT/figs"
  $RPY "$C/leg_jump.py" "$OUT/fig_rec.npz" ;;
*)
  sed -n 2,16p "$0"; exit 1 ;;
esac
