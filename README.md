# exudyn-llm-control

An RL environment and benchmark that asks LLMs to do **control engineering**: write a feedback
controller for a cart with an inverted single, double or triple pendulum. The controller is verified
in **Exudyn** multibody simulation under randomized physics, sensor noise, pushes and actuator delay.
The physics model is ported from the author's N-link pendulum research code (Exudyn kinematic tree:
prismatic cart, revolute rod links, relative angles).

```
prompt (plant + conventions + task) ──► LLM ──► def make_controller(p): ... return control
                                                        │  sandboxed child process: sees ONLY nominal params + noisy obs
grader (trusted): Exudyn plant with hidden, randomized masses/lengths, noise, pushes, delay
        └─► K episodes ──► score per episode (survival, position error, angle error, smoothness) ──► reward ∈ [0, 1]
```

## Why this is a good RL task
* **The verifier is physics, not unit tests.** No answer key: a controller is good if the plant stays up.
* **It needs reasoning.** The sign convention (positive angle leans towards −x) is stated, but the
  intuitive cart-position feedback is wrong for an inverted pendulum. Models that linearise and design
  LQR / pole placement beat models that guess PD gains. Single-pendulum balance is solvable by careful
  PD; robust control with delay, double and triple pendulums and swing-up need real design.
* **It has a dense signal.** Partial credit for survival time and tracking quality.
* **Overfitting is hard by design.** Training prompts are procedurally generated (masses, lengths,
  force limits, delays), and every episode re-randomises the true plant around the stated nominal values.

## Task families

| family | split | difficulty | what makes it hard |
|---|---|---|---|
| `balance` | train (generated) + test | 1 | sign conventions; friction / short-pole / heavy variants in test |
| `track` | train + test | 2 | move the cart to a per-episode target while balancing |
| `robust_balance` | train + test | 3 | 1–3 steps actuator delay, tip pushes, unmodelled friction |
| `double_balance` | **test_ood** | 4 | 2 links (never trained on) |
| `swing_up` | **test_ood** | 4 | energy-based swing-up + catch, hybrid control |
| `triple_balance` | **test_ood** | 5 | 3 links, 80 N limit |

Every family ships a reference solution (`tasks/*/ref.py`: LQR from an analytic linearization;
delay-compensating discrete LQR; energy swing-up + LQR catch). The tests check that each one passes.

## Reward and status
Per episode: falling over (angle limit) or leaving the rail gives `0.3 × survived fraction`. Surviving
gives `0.5 + 0.5 × quality`, where quality combines RMS cart error, RMS angle and RMS force change over
the second half. Swing-up has its own score (time upright, cart error, smoothness, partial credit for
height). The task reward is the mean over K episodes (8 for evals, 4 during training).
`status` ∈ `no_code, violation, load_error, timeout, crash, init_error, runtime_error, invalid_action, fail, partial, pass`.

## Anti-exploit design

| exploit | defence |
|---|---|
| touch the simulator, read the true physics or the seeds | **process split**: the submission runs in a child process and only ever receives nominal params + noisy observations. This is a real boundary, not a filter. |
| overfit to the nominal numbers | the true plant is re-randomized (±10–30 %) every episode |
| max-force bang-bang / huge gains (fine in an ideal sim, destroys real actuators) | sensor noise, force clipping, smoothness term in the score (tested: bang-bang survives but cannot pass) |
| hang, burn CPU, crash, NaN, garbage output | CPU-time budgets enforced *inside* the child (ITIMER_PROF), wall-clock backstop, crash containment, status codes |
| fork / kill / network / files (DoS on the training job) | AST rules (allow-listed imports, no `open/eval/getattr`, no dunder access, no numpy file I/O), rlimits, Docker / Apptainer backends |
| print junk into the protocol | child stdout is redirected to /dev/null; the protocol uses a private file descriptor |

Time limits use the **child's CPU time**, not wall time. A correct controller is not failed because the
node is busy (found the hard way: 8 graders on 2 cores timed out correct references).

## Quick start (Linux / WSL)
For your own machine. Requires [conda](https://conda-forge.org/download/) (Miniforge or Miniconda).
Python 3.12 is recommended: Exudyn publishes ready-made wheels for it on x86_64 and aarch64.
On CSC supercomputers do **not** create conda environments (CSC has deprecated them on its shared file
systems); use a module + venv instead, see [Scale-out on CSC Roihu](#scale-out-on-csc-roihu).
```bash
conda create -n exudyn-llm-control python=3.12 -y
conda activate exudyn-llm-control
pip install -e ".[dev,eval]"
pytest -q                                         # 75 tests, ~40 s
python scripts/validate_refs.py --generated 20    # references vs every family
python scripts/eval.py --backend ref              # pipeline smoke test: every task passes
```
Docker sandbox: `docker build -t exuctrl-sandbox docker/ && EXUCTRL_SANDBOX=docker pytest -q`

Benchmark a model behind any OpenAI-compatible endpoint (vLLM, OpenRouter, Ollama):
```bash
python scripts/eval.py --backend openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-Coder-7B-Instruct --samples 8
python scripts/report.py runs/<a>.jsonl runs/<b>.jsonl --out runs/compare.md
```

## Scale-out on CSC Roihu
Use CSC's Python module plus a small venv on top, not conda
([CSC: conda environments are deprecated on its file systems](https://docs.csc.fi/support/tutorials/conda/)).
See [`slurm/README.md`](slurm/README.md). Generation runs on a GH200 node (vLLM), grading on that node's
72 Grace cores. In short:
```bash
bash slurm/setup_roihu.sh project_XXXXXXX                      # once: venv + model downloads
sbatch --account=project_XXXXXXX slurm/test_roihu.sh           # 15-min smoke test
bash slurm/bench_sizes.sh project_XXXXXXX                      # Qwen2.5-Coder 0.5B → 7B baselines
MODEL=Qwen/Qwen2.5-Coder-3B-Instruct TAG=3b sbatch --account=project_XXXXXXX slurm/train_roihu.sh
```

## Layout
```
exuctrl/sim.py           Exudyn N-link cart-pendulum (ported from the nlink_rl research code)
exuctrl/linear.py        analytic upright linearization (validated against Exudyn to 1e-5)
exuctrl/scenario.py      episode loop: randomisation, noise, pushes, delay, termination, scoring
exuctrl/sandbox.py       child-process controller proxy; subprocess / docker / prefix (Apptainer)
exuctrl/runner_child.py  the child: loads the submission, CPU budgets, JSON protocol
exuctrl/static_checks.py AST rules
exuctrl/grader.py        status logic, ParallelGrader (process pool)
exuctrl/tasks.py         families, procedural generator, splits
exuctrl/prompts.py       prompt builder (versioned)
tasks/<family>/          task.json + ref.py
scripts/                 eval, report, grade_rollouts (sharded), train_grpo, validate_refs, dump_prompts
slurm/                   CSC Roihu jobs: setup, smoke test, eval, size sweep, train
```

## Limitations / next steps
* Single-turn. The natural next step is multi-turn and agentic: the model gets a `simulate()` tool with
  trajectories and failure reasons, and can iterate, as an engineer tuning a controller would.
* Only cart-pendulums so far. Next is a hydraulic crane or excavator boom (Exudyn hydraulic actuators,
  closed kinematic loops), and an MJCF/MuJoCo backend for one family to show the benchmark isn't tied to one simulator.
* Scores depend on the tolerances in `task.json`. They are calibrated so the references score ≥ 0.85–0.98.
  A stronger reference would justify tightening them.
