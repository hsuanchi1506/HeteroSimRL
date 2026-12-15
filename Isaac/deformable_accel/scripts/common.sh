# Sourced by the other scripts. Set these before running (or export them in your shell):
#   PY   python of the Isaac Lab 3 venv (Isaac Lab main + Newton 1.9.0.dev0); default: python on PATH
#   OUT  folder for logs / probe json / eval json; default: <this folder>/../runs (git-ignored)
#   CUDA_VISIBLE_DEVICES  the GPU to use (set it yourself; nothing here picks a GPU)
set -u
HERE=$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)
PY=${PY:-python}
OUT=${OUT:-$HERE/runs}
mkdir -p "$OUT"
export PYTHONUNBUFFERED=1 OMNI_KIT_ACCEPT_EULA=YES
export WARP_CACHE_PATH=${WARP_CACHE_PATH:-${TMPDIR:-/tmp}/warp-cache-$(id -u)}
# Finger-pad contact stiffness / damping (IL3_KE_VALUE / IL3_KD_VALUE on shapes matching IL3_KD_SHAPES):
#   task : as the task builds them (10,000 / 200 from mjc:solref)  -> no override
#   mass : mass-scaled pads 150 / 3
#   n5458: 2,500 / 100 (newton-physics/newton#5458 default)
pads_env() {
  case ${1:-task} in
    task) echo "" ;;
    mass) echo "IL3_KE_VALUE=150.0 IL3_KD_VALUE=3.0 IL3_KD_SHAPES=finger_pad" ;;
    n5458) echo "IL3_KE_VALUE=2500.0 IL3_KD_VALUE=100.0 IL3_KD_SHAPES=finger_pad" ;;
    *) echo "unknown PADS=$1 (task|mass|n5458)" >&2; return 1 ;;
  esac
}
# Rule that moves the VBD iteration count up the ladder during training (il3_auto_fidelity4.py, rule "early")
AF_RULE="IL3_AF_RULE=early IL3_AF_UP=0.9 IL3_AF_WINDOW=100 IL3_AF_DELTA=0.05 IL3_AF_HOLD=50"
ALLEGRO_KEEP=index_link_3,middle_link_3,ring_link_3,thumb_link_3,palm_link
