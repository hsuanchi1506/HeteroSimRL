# Deformable lift: faster PPO training with Isaac Lab 3 + Newton VBD

Code for speeding up PPO training of the Isaac Lab 3 deformable lift tasks (`Isaac-Lift-Cloth-Franka`,
`Isaac-Lift-Cable-Franka`, `Isaac-Lift-Soft-Franka`) and of our own Kuka-Allegro cloth lift task, on the Newton
backend (VBD for the deformable, MuJoCo-Warp for the robot, coupled through proxies).

Nothing in Isaac Lab, Newton or rsl_rl is edited. Every change is a small Python module that patches functions at
runtime in its own process, switched on by environment variables. The modules are chained: each one installs its
patch and then runs the next script on the command line, ending with `il3_listidx.py`, which runs `isaaclab train` /
`isaaclab play`.

## Software

- Isaac Lab `main` at commit `3e7e6137089d1db8823f3011941ab1ee73cc9954` (source unmodified)
- Newton `1.9.0.dev0` as installed by that Isaac Lab; rsl_rl 5.x
- Optional second environment: the same, with only Newton replaced by commit `563d851e` (newton-physics/newton#5458),
  installed with `pip install --no-deps --reinstall-package newton <newton source at 563d851e>`.

## Running

Set `PY` to the python of the Isaac Lab venv and choose the GPU with `CUDA_VISIBLE_DEVICES`. Logs, probe and eval
files go to `$OUT` (default `runs/`); checkpoints go to `logs/rsl_rl/...` under this folder. Both are git-ignored.

```bash
export PY=/path/to/isaaclab/venv/bin/python CUDA_VISIBLE_DEVICES=0
scripts/train.sh cloth-accel 45                    # PPO training, 801 iterations
scripts/eval.sh cloth logs/rsl_rl/<exp>/<run>/model_400.pt
scripts/timing.sh Isaac-Lift-Cloth-Franka 3 <checkpoint.pt>      # per-iteration time at VBD 3 (empty GPU)
NSYS=1 scripts/timing.sh ...                       # plus an Nsight Systems capture with NVTX ranges
scripts/physcmp.sh                                 # does il3_grav_patch.py change the physics?
```

Training presets (`scripts/train.sh`):

| preset | task | envs | substeps | VBD iterations | other |
|---|---|---|---|---|---|
| cloth-ref | Isaac-Lift-Cloth-Franka | 2048 | 2 | 10 | task as built |
| cloth-accel | same | 2048 | 2 | 3 → 5 → 10 | mass-scaled finger pads; full-surface contact only on the finger pads |
| cable-ref | Isaac-Lift-Cable-Franka | 8192 | 4 | 10 | task as built |
| cable-accel | same | 8192 | 4 | 3 | mass-scaled finger pads; contact gap 0.002 |
| soft-ref | Isaac-Lift-Soft-Franka | 2048 | 2 | 10 | task as built |
| soft-accel | same | 2048 | 2 | 3 | mass-scaled finger pads; proxy collide interval 2 |
| allegro-ref | AC-Lift-Cloth-KukaAllegro-Train | 2048 | 2 | 10 | task as built |
| allegro-accel | same | 2048 | 2 | 3 → 5 → 10 | full-surface contact only on fingertips and palm |

"3 → 5 → 10" means the VBD iteration count starts at 3 and moves up during training (`il3_auto_fidelity4.py`, rule
`early`: when the 25-iteration mean training success reaches 0.9, or it gained less than 0.05 over the last 100
iterations). `PADS=task|mass|n5458` overrides the finger-pad contact stiffness / damping; `GRAV=patch` adds
`il3_grav_patch.py`.

## Files

Chain modules (training and evaluation):

| file | what it does | switch |
|---|---|---|
| `il3_shape_contact_nv.py` | sets contact stiffness / damping (`shape_material_ke/kd`) of chosen shapes | `IL3_KE_VALUE`, `IL3_KD_VALUE`, `IL3_KD_SHAPES` |
| `il3_auto_fidelity4.py` | changes the VBD iteration count during training | `IL3_AF_LADDER`, `IL3_AF_RULE`, ... |
| `il3_contact_knobs.py` | full-surface contact on chosen shapes only; fixed VBD iterations | `IL3_FULLSURF_KEEP`, `IL3_VBD_ITERS`, ... |
| `il3_soft_knobs.py` | proxy collide interval, VBD tile solve | `IL3_COLLIDE_INTERVAL`, `IL3_VBD_TILE` |
| `il3_grav_patch.py` | cheaper handling of the per-reset gravity model change | `IL3_GRAV_MODE` (`skip` or `patch`) |
| `il3_listidx.py` | lets command-line overrides index into lists, then runs `isaaclab` | — |
| `nan_probe.py` | records NaN / reward terms during training (`--probe out.json`) | — |
| `il3_eval.py` | success rate of a checkpoint (`isaaclab play`) | — |
| `il3_fast_contacts.py`, `il3_auto_shapes.py`, `il3_gather_linear.py` | experimental contact changes, loaded by `il3_listidx.py` only when their variables are set | `IL3_FULLSURF_SHAPES`, `IL3_FULLSURF_AUTO`, `IL3_GATHER_LINEAR` |
| `il3_upright.py`, `il3_cable.py`, `il3_arm_gravcomp.py` | optional success / reward variants and a diagnosis, also loaded only when their variables are set | see each file |

Timing and diagnosis: `il3_bench.py` (env.step time with random actions), `il3_nvtx.py` (NVTX ranges for nsys),
`il3_physcmp.py` + `tools/physcmp_cmp.py` (step-by-step state comparison), `il3_grav_diff*.py`, `il3_traj.py`
(object trajectory), `il3_kick2.py` (scripted state-machine controller for the Franka tasks), `tools/nsys_ana.py`.

`allegro_cloth/`: the Kuka-Allegro cloth task. `allegro_cloth_env_cfg.py` builds the scene, `act_env_cfg.py` adds
rewards, observations and terminations for training and registers `AC-Lift-Cloth-KukaAllegro-Train`,
`ac_register.py` is the chain module that registers it. `act_sanity.py` / `ac_bench.py` are pre-training checks and
timing with a scripted grasp; `act_cost.py` computes the training cost from the run folder (`RUN_DIR`).

Some docstrings refer to dated experiment rounds in our notes; they are not needed to run the code.

## Not in git

Checkpoints, logs, TensorBoard events, videos, images, `.npz` / `.csv` / `.json` outputs and Nsight captures
(see `.gitignore`).
