---
venue: ICRA
year: 2024
repo: arc-l__remp
url: https://github.com/arc-l/remp
commit: 6cfcf6a
paper: Toward Optimal Tabletop Rearrangement with Multiple Manipulation Primitives
languages: Python
ros: none
upstream_docker: prebuilt image (arcldocker/remp:latest, no Dockerfile; works)
replication_files: Dockerfile, .dockerignore, docker/run_demo.sh, docker/run_case.py, docker/summarize.py
base_image: arcldocker/remp@sha256:42f58ecbc413f46dccd62cccfcf9155782789936e0dd92a9f7ecc765bb706285 (Ubuntu 22.04 + miniforge env drag, OMPL 1.6.0, pybullet 3.2.5)
gpu_required: "no"
data: bundled (sim_tests/*.txt, 40 cases)
demo: headless mini-benchmark of PMMR-40 (MCTS) vs HBFS (greedy) on case_4_1, case_5_1, case_6_1 (4/5/6 objects), plan + PyBullet DIRECT execution, upstream benchmark log format and timeouts
run_command: docker build --progress=plain -t osrr/arc-l__remp:demo . && docker run --rm --name osrr_remp osrr/arc-l__remp:demo
result: success
result_detail: PMMR-40 solved 3/3 (6/6/8 actions, 208/175/248 s planning, 17-22 s robot time) vs paper 98% / 8.9 actions / 265 s; HBFS solved 0/3 in the default run (1 crash, 1 hit the 20-action cap, 1 timeout) and 1/1 in a rerun of case_6_1 (8 actions, 45 s) vs paper 54.5% / 13.7 / 30 s; PMMR-40 alone also solved case_4_1 in a debug run (8 actions, 285 s)
fixes: wrapper docker/run_case.py makes the hardcoded MCTS budget (MCTS(40,pool)) configurable without editing upstream; demo script writes planner output to a file and SIGKILLs leftover workers, because an orphaned HBFS multiprocessing worker kept the output pipe open after `timeout` and hung the run; crashed or timed-out runs (which upstream benchmark.sh leaves unlogged) are counted as failures; pandas added for summaries
image_size: 4.93 GB
build_minutes: 6 (pull of the 4.85 GB upstream image; the layer on top builds in seconds)
work_minutes: 115
date: "2026-12-05"
---

## Summary
REMP plans tabletop rearrangement of 4 to 8 flat, irregular objects with two primitives: pick-n-place and pick-n-drag. Dragging is planned with OMPL RRT in SE(2). The paper's planner, PMMR, is a parallel MCTS with a 40 s budget per action. The baseline, HBFS, is a greedy best-first search. Planned actions run on a simulated UR5e with suction in PyBullet.

The authors publish a prebuilt Docker image, `arcldocker/remp:latest`, which has OMPL 1.6 with Python bindings already compiled. The replication image is built on top of it, pinned by digest, with the repo copied in. It runs a headless mini-benchmark with the same CLI, the same log format and the same per-run timeouts as `benchmark.sh`.

PMMR-40 solved all three cases (4, 5 and 6 objects) with 6 to 8 actions and about 175 to 250 s of planning, in line with the paper's 98% / 8.9 actions / 265 s. HBFS was unreliable, as the paper reports (54.5% completion). Everything ran CPU-only.

## Repository
- `environment.py`: PyBullet environment (UR5e + suction), case loader and the plan/execute loop. CLI: `--method mcts|greedy --case <name> [--log] [--gui]`.
- `mcts/search.py`, `mcts/node.py`: PMMR (MCTS whose rollouts run in a `multiprocessing.Pool(cpu_count-1)`).
- `greedy.py`: HBFS, which runs 15 parallel greedy searches and keeps the cheapest.
- `utils.py`, `constants.py`: geometry helpers and constants.
- `sim_tests/`: 25 simulated cases and 15 real-robot cases.
- `benchmark.sh`: 40 cases × 5 trials × 2 methods (timeouts 1000 s / 200 s). This would take many hours.
- `get_benchmark.py`: aggregation, with a hardcoded log name.
- `install.sh`: manual conda + OMPL build.
- `run_container.sh`: runs `arcldocker/remp:latest` with the repo mounted and X11 forwarded.
- No Dockerfile; there is no deep learning in this repo.

## Steps
1. Read the README, `install.sh` and `run_container.sh`. The upstream route is the prebuilt image `arcldocker/remp:latest` (4.85 GB, built 2024-04-21). It pulled fine. Probe: the conda env `drag` imports `ompl` (1.6.0), `pybullet`, shapely 2.0.1 and numpy 1.24.3 without problems, and `/root/remp` is empty (meant to be bind-mounted).
2. Added a root `Dockerfile`: `FROM arcldocker/remp@sha256:42f5…` + `COPY . /root/remp` + pandas + `MPLBACKEND=Agg`. Wrote `docker/run_case.py`, which patches `mcts.search.MCTS` so the hardcoded 40 s budget comes from `$MCTS_TIME` and then `runpy`-executes `environment.py` unchanged. Wrote `docker/run_demo.sh` (loops over cases and methods with the upstream timeouts) and `docker/summarize.py` (per-run and per-method tables).
3. First test, HBFS on case_4_1: 16 drag actions without converging, then the 200 s timeout. A debug wrapper (monkeypatched `pick_drag`/`pick_place`/`suction_activate`) confirmed that the simulated robot works. Suction attaches, and objects end within a few mm of the commanded pose. HBFS is just shuffling objects through buffer poses.
4. First mini-benchmark with PMMR-10 (paper ablation budget): case_4_1 crashed at step 1 with `AssertionError` in `solve_drag_rrt_pool` (`assert is_state_valid_rrt_pool(start())`). After execution in sim, the object poses are read back, and the 4 mm-buffered polygons can then touch. This is an upstream robustness issue; `benchmark.sh` silently drops such runs. Then case_5_1 PMMR was very slow under host load, so I stopped the run.
5. Debug run of PMMR-40 on case_4_1: solved in 8 actions, 285 s planning, 23 s robot time. MCTS made 1600 to 3000 iterations per call. So the demo default was switched to the paper setting, PMMR-40.
6. Full default demo, PMMR-40 + HBFS, 3 cases: 1612 s wall time (see Result). During HBFS on case_6_1, `timeout` killed the main process, but an orphaned multiprocessing worker (PPid 1, sleeping) kept the output pipe open, and the script hung until I killed it manually. Fix: the planner output now goes to a file, `timeout -k 5`, then `pkill -9 -f docker/run_case.py` after every run. I verified the fix with HBFS on case_6_1, which ran to completion and, this time, solved the case (8 actions, 44.8 s planning).
7. PASS criterion: every run produced a log row (crash or timeout = failure row) and at least one run solved its case.

## Result
Default run (PMMR-40 and HBFS, 1 trial each, 16-core host shared with other jobs):
```
[demo] per run:
test_case method  success  steps  planning_time  robot_time
 case_4_1   mcts        1    6.0        207.791      17.163
 case_4_1 greedy        0    NaN            NaN         NaN     <- all 15 HBFS workers AssertionError -> ValueError: min() arg is an empty sequence
 case_5_1   mcts        1    6.0        175.257      18.792
 case_5_1 greedy        0   20.0         26.007      30.294     <- hit the 20-action cap
 case_6_1   mcts        1    8.0        248.134      21.840
 case_6_1 greedy        0    NaN            NaN         NaN     <- timeout (hung after step 6)
[demo] per method (mean over runs; steps = number of actions, times in s):
        runs  success_rate  actions  planning_time  robot_time
greedy     3           0.0   20.000         26.007      30.294
mcts       3           1.0    6.667        210.394      19.265
[demo] RESULT: PASS (3/6 runs solved)
```
Further runs: PMMR-40 on case_4_1 succeeded with 8 actions, 285.5 s planning and 23.4 s robot time. HBFS on case_6_1 (after the fix) succeeded with 8 actions, 44.8 s planning and 18.5 s robot time. PMMR-10 on case_4_1 crashed (RRT start-state assert); HBFS on case_4_1 (2 more runs) failed (no convergence in 200 s, 20-action cap).

Comparison with the paper (Table I, simulation, 25 cases × 5 trials):

| | Completion | Actions | Plan time | Robot time |
|---|---|---|---|---|
| PMMR-40, paper | 98.0% | 8.90 | 264.99 s | 29.17 s |
| PMMR-40, here (4 runs, 3 cases) | 4/4 | 7.0 | 229 s | 20.3 s |
| HBFS, paper | 54.5% | 13.72 | 30.04 s | 36.22 s |
| HBFS, here (6 runs, 3 cases) | 1/6 | 8 (the one success) | 45 s (the one success) | 18.5 s |

The qualitative result is reproduced: PMMR is far more reliable than HBFS, and HBFS plans faster per step. The 4 to 6 object cases are the easy end of the paper's 4 to 8 object range, which explains the lower action counts. Robot time is simulated wall time, so it is not directly comparable to the paper's figure.

## How to reproduce
```
git clone -b osrr-replication https://github.com/OpenSourceRoboticsRepos/arc-l__remp.git
cd arc-l__remp
docker build --progress=plain -t osrr/arc-l__remp:demo .
docker run --rm --name osrr_remp osrr/arc-l__remp:demo                       # ~25 min
docker run --rm --name osrr_remp -e CASES="case_7_1 case_8_1" -e TRIALS=2 osrr/arc-l__remp:demo
docker run --rm --name osrr_remp -e MCTS_TIME=10 -e METHODS=mcts osrr/arc-l__remp:demo   # PMMR-10
docker run --rm --name osrr_remp osrr/arc-l__remp:demo bash -ic 'bash benchmark.sh'      # full upstream benchmark, many hours
```

## Limitations / notes
- The sample is small: 3 of 40 cases, 1 trial each, plus a few extra runs. It is not a statistically meaningful success rate. The 7 and 8 object cases and the real-robot layouts were not run.
- PMMR is a fixed-time anytime planner over `cpu_count-1` processes (15 here). Its search depth and quality depend on CPU speed and on host load, and the host was shared with other jobs (load 5 to 12). Results are not deterministic, despite seed 42, because of multiprocessing timing.
- Upstream robustness issues (not patched): `assert` statements in the RRT validity check abort a run when sim readback leaves buffered polygons touching (seen with PMMR-10 and with all HBFS workers, which then gives `min()` of an empty list). Orphaned HBFS workers can outlive `timeout`, which upstream `benchmark.sh` would also hit. Runs that crash or time out leave no line in the upstream log, so `get_benchmark.py` would ignore them; the demo counts them as failures.
- PyBullet runs in DIRECT mode, CPU only (the host GPU was down; none is needed). The `--gui` path was not tested.
- The image depends on the authors' Docker Hub image (pinned by digest). `install.sh` (conda + OMPL source build) was not exercised.
