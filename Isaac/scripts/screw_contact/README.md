# Screwing contact diagnosis (Play2Perfect)

Meeting 2026-10-14, TODO4 (why is a Hetero Play2Perfect step about twice the mean of the single-task steps?) and TODO4.5 (what does PhysX spend that time on?). Chinese version: [README.zh-TW.md](README.zh-TW.md). Measured 2026-10-14 to 10-21 on gputw1 (RTX PRO 6000 Blackwell, Isaac Lab 2.3.2.post1, Isaac Sim 5.1, PhysX 5.6).

**Diagnosis only.** The collision changes below (removing a shape, prisms instead of cylinders) change the physics; training and evaluation keep the official scene.

## Findings

### 1. Screwing's step time is one contact-finding kernel

Union scene, 12,288 envs, trained Hetero policy (`p2p_hetero`, epoch 10,000, deterministic actions). For each task mix every env is reset, 300 policy steps run so the parts are in contact, then 4 policy steps are recorded with the PyTorch profiler (CUPTI sees PhysX's kernels). Times are per policy step (2 PhysX steps). The profiler slows the steps, so the step times are for comparing mixes, not training speed.

| Mix (12,288 envs) | Step | GPU kernels | Narrowphase (finding contacts) | Solver | `convexCoreTrimeshNphase_Kernel32` |
|---|---|---|---|---|---|
| All tight insertion | 90 ms | 35 ms | 3 ms | 4 ms | none |
| All beam step 2 | 134 | 83 | 38 | 6 | none |
| All beam step 1 | 192 | 112 | 19 | 7 | none |
| 768 screwing, the rest tight insertion | 512 | 456 | 417 | 5 | 399 |
| Hetero (3,072 per task) | 589 | 517 | 456 | 8 | 413 |
| All screwing | 726 | 650 | 559 | 10 | 470 |

- The kernel takes 399 ms with 768 screwing envs and 470 ms with 12,288: 16 times the envs, 18% more time. A step's time depends on whether some envs are screwing, much less on how many.
- The other three tasks never run this kernel.

### 2. Which pair of shapes: remove one at a time

Mix "768 screwing" (`profile_p2p.py --drop_collision`, which removes the `<collision>` elements matching a pattern from a temporary copy of the screwing task's URDF; the other tasks are unchanged):

| Removed | Step | Narrowphase | `convexCoreTrimeshNphase` |
|---|---|---|---|
| Nothing | 512 ms | 417 ms | 399 ms |
| Fixture's threaded hole (`one_leg_hole_detail`, SDF mesh) | 495 | 405 | 394 |
| Leg's thread (`square_table_leg4_thread`, SDF mesh, about 27,000 vertices) | **100** | 6 | none |
| Fixture's 3 cylinders (`hole_inact_0/1/2_c`) | **105** | 14 | none |
| (reference) all tight insertion | 90 | 3 | none |

The slow pair is the fixture's three `<cylinder>` collisions against the leg's thread mesh. The cylinders stand in for the table's other three leg holes, which this task never uses. PhysX 5.6 keeps a URDF cylinder as an exact cylinder ("convex core" shape), and exact cylinder against triangle mesh runs `convexCoreTrimeshNphase` (read from the kernel names; whether this path uses the thread's SDF was not checked in the PhysX source).

### 3. The same cylinders as 24-sided prisms

`--cylinders_as_mesh` (`hetero_p2p/urdf_patch.py`) replaces each `<cylinder>` by a closed 24-sided prism of the same radius and length, which the URDF importer turns into a convex hull. The slow kernel disappears; the standard convex-vs-mesh path (`convexTrimeshNarrowphase`) takes 33 ms with all envs screwing.

| Mix (profiled) | Exact cylinders | 24-sided prisms | Ratio |
|---|---|---|---|
| 768 screwing | 512 ms | 104 ms | 4.9 |
| Hetero | 589 | 168 | 3.5 |
| All screwing | 726 | 224 | 3.2 |

The physics changes too. Released screwing policy, official offline evaluation (1,024 envs per task, deterministic, randomisation off):

| Scene | Screwing success | Sub-goals reached | Valid episodes | Evaluation time |
|---|---|---|---|---|
| Official (rerun 10/15, same as 10/10) | 61.0% | 0.76 | 1,022 | 24 min |
| Prisms | 65.8% | 0.82 | 1,014 | 7 min |

The evaluation is deterministic (the rerun gives exactly the 10/10 result); the noise comes from sampling the start states, about ±1.5 points per rate. The difference (4.8 points) is about 2.3 times the standard error of a difference. A shape change this small already changes the task, so the prisms are not used for training.

Estimate from the profiled times: with prisms the Hetero step (168 ms) is within 5% of the mean of the four single-task steps (90 / 134 / 192 / 224 ms, mean 160 ms); with the official scene it is 589 ms against 286 ms.

### 4. With exact cylinders the thread sinks into them

Same policy and seed, 64 envs per task, 20 s, official scene vs prisms. Depth = how far a thread vertex is inside a cylinder (radius 16 mm, length 27 mm), every 3rd frame (30 fps recording), every 5th thread vertex.

| 64 screwing envs, 20 s | Exact cylinders | 24-sided prisms |
|---|---|---|
| Envs whose thread touches a cylinder (within 2 mm, or inside) | 16 | 11 |
| ... of those, deeper than 10 mm afterwards | 15 | 0 |
| Max depth | 13.5 mm (the cylinder's centre, where the depth measure tops out) | 1.8 mm |
| Env-frames touching or inside | 8.2% | 0.4% |

- 14 of the 15 go deeper than 10 mm within 0 to 2 frames (1/30 s each) of the first touch; the last one sits next to the cylinder for about 4 s first (`sink_onset.py`, every frame). Leg speeds just before the touch are 0.12 to 0.98 m/s, and the 4 slowest (under 0.2 m/s) sink just the same. So it is not a fast impact passing through; the exact cylinder barely pushes the thread back from the first touch. Why is not visible from outside PhysX (not verified).
- Both scenes drop the leg onto the cylinders (16 and 11 envs; the trajectories differ once the actions differ); with prisms it bounces off.
- The largest jumps of a leg in the videos are resets (`leg_jump.py`): the episode timer runs out (10 s, restarted at each sub-goal) or the episode ends otherwise, and the official reset places the leg again (table centre ±10 cm in x and y, ±2 cm in height, random orientation; fixture x ±18.75 cm, y ±10 cm), about 8 cm above the fixture. Other fast moves: the fingers pushing the leg (env 7, 0.3 to 0.5 s, about 0.5 m/s) and the leg turning while stuck in a cylinder.

### Open questions

- Does the convex-core path use the thread's SDF, or test triangles one by one? (PhysX source.)
- Is the kernel slow because of the sunk envs, or because of any touching cylinder-thread pair? A test: profile the first steps after a reset, before any leg reaches the fixture.
- A minimal scene (one exact cylinder, one triangle mesh, no robot) would separate this from Play2Perfect.

## Files

| File | Contents |
|---|---|
| `../../hetero_p2p/urdf_patch.py` | Temporary URDF copies: `--drop_collision object:PAT hole:PAT` removes matching `<collision>` elements; `--cylinders_as_mesh` (`--prism_sides`, default 24) turns `<cylinder>` collisions into closed prisms |
| `../profile_p2p.py` | GPU kernels of a step per task mix, grouped by PhysX stage (sections 1 to 3) |
| `../eval_p2p.py`, `../record_video_p2p.py` | Take the same flags; the recording stores poses only, plus sub-goals reached per env (`hetero_p2p/pose_record_p2p.py`) |
| `run.sh` | The commands, one step per argument: `profile`, `drop`, `prism`, `eval`, `record`, `analyse` |
| `sink_depth.py` | Depth of the thread inside the cylinders: max depth, share of env-frames and of envs deeper than 1 / 5 / 10 mm |
| `touch_count.py` | Envs that touch, how deep afterwards, share of env-frames touching |
| `sink_onset.py` | Frame by frame around the first touch, for envs deeper than 10 mm; leg speed before |
| `sink_series.py` | Per frame: envs inside by more than 1 mm, both scenes (JSON for a chart); per env first touch |
| `sink_video.py` | One env side by side, exact cylinders vs prisms (MuJoCo draws the recorded poses) |
| `fixture_figs.py` | Pictures of the fixture, cylinders, leg and thread, the real table top for comparison, and a close-up video |
| `leg_jump.py` | Where a recorded leg jumps between frames (resets) |

## Running

```bash
cd ~/play2perfect
CK=~/runs/p2p_train/0_p2p_hetero/light/ep010000.pth PY=~/envs/p2p/bin/python \
  bash ~/HeteroSimRL/Isaac/scripts/screw_contact/run.sh profile    # also: drop, prism, eval, record
RENDER_PY=~/envs/render/bin/python bash ~/HeteroSimRL/Isaac/scripts/screw_contact/run.sh analyse
```

- 12,288 envs use up to about 48 GB of GPU memory and about 11 min to build the scene; check that the GPU is free first.
- `analyse` needs no Isaac Sim (numpy, mujoco with EGL, imageio-ffmpeg, pillow). Its scripts were checked on 2026-10-21 against the recordings behind the numbers above: same numbers, same JSON, same pictures.
- Raw data on gputw1: `~/runs/p2p_profile/` (section 1), `~/runs/p2p_profile_drop/` (2), `~/runs/p2p_cyl/` (3), `~/runs/p2p_video/sink/` (4).
