# exudyn-llm-control

An RL environment and benchmark that asks LLMs to do **control engineering**: write a feedback
controller for a cart with an inverted single, double or triple pendulum. The controller is verified
in **Exudyn** multibody simulation under randomized physics, sensor noise, pushes and actuator delay.
The physics model is ported from the author's N-link pendulum research code (Exudyn kinematic tree:
prismatic cart, revolute rod links, relative angles).

**Headline result:** no open model up to 32B solves it out of the box (best pass@1 1.8%). 300 GRPO steps on
Qwen2.5-Coder-14B raise episode survival from 4% to 68% on unseen task instances and from 1% to 56% on harder
hand-made variants, without reward hacking, but by collapsing onto an angle-only PID that cannot hold the cart
at its target, so pass rates stay low. Neither a cart-weighted training reward nor multi-turn simulation feedback
breaks that plateau: the missing piece is control knowledge, not effort or information. See [Results](#results).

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

Evaluation splits: `train` = generated instances that GRPO also trains on (g0–g19), `train_heldout` = generated
instances training never sees (g200+, same distribution; `--heldout-generated`), `test` = the hand-made variants
above, `test_ood` = families never trained on. Before/after comparisons should use `train_heldout` and `test`.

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

## Results

All runs on CSC Roihu (one NVIDIA GH200 per job), prompt v1. Evaluation: every task, 8 randomised episodes
per answer, temperature 0.7, vLLM generation. pass@1 = share of answers whose mean episode score reaches the
task's pass threshold (0.85; 0.8 for `robust_balance`).

### Baselines: no open model solves it

71 tasks × 8 samples. "Survived" = episodes that stay up for the full 10 s.

| model | mean reward | pass@1 | episodes survived | main failure |
|---|---|---|---|---|
| Qwen2.5-Coder-0.5B / 1.5B / 3B | ≤ 0.003 | 0 | 0% | Python bugs (state updated without `nonlocal`), rule violations |
| Qwen2.5-Coder-7B | 0.011 | 0 | 0.5% | runtime errors; controllers no better than doing nothing |
| **Qwen2.5-Coder-14B** | **0.047** | 0.9% | **5%** | calls the non-existent `scipy.linalg.lqr` |
| Qwen2.5-Coder-32B | 0.014 | 0 | 1% | same, plus wrong matrix shapes |
| Qwen3-8B (thinking) | 0.015 | 0.9% | 1% | out of tokens while reasoning (12k limit) |
| Qwen3-14B (thinking) | 0.038 | 1.8% | 2% | controllers run but fall (sign errors); 100 min per benchmark |

A do-nothing controller (u = 0) falls after 0.4–0.9 s. The models' controllers that run typically fall after
~0.5–1 s: they push the wrong way, which is the sign-convention trap the benchmark is built around.
The larger models know the right method (LQR) but get the SciPy API or the sign wrong. Every passing 14B answer
uses `scipy.linalg.solve_continuous_are` correctly. Nothing comes close on the double/triple pendulum or swing-up.

### GRPO on Qwen2.5-Coder-14B

300 steps, LoRA r16, lr 1e-5, 8 samples × 4 generated train tasks per step, 4 episodes per grade, temperature 0.8,
~37 s per step with vLLM colocate. Evaluated with 16 samples on 131 tasks (incl. 60 `train_heldout`) at every
50-step checkpoint.

| episodes survived | base | step 100 | step 150 | step 200 | step 250 | step 300 |
|---|---|---|---|---|---|---|
| train (instances seen in training) | 3% | 2% | 16% | 47% | 57% | **67%** |
| **train_heldout** (unseen instances) | 4% | 2% | 16% | 47% | 58% | **68%** |
| **test** (harder hand-made variants) | 1% | 3% | 9% | 38% | 51% | **56%** |
| test_ood (double/triple, swing-up) | 0% | 0% | 0% | 0% | 0% | 0% |

| after 300 steps | base | trained |
|---|---|---|
| mean reward, train_heldout | 0.037 | **0.531** |
| pass@1, train_heldout | 0.8% | 2.4% |
| pass@1, test | 0% | 0% |
| answers that crash | 60% | **4%** |
| use LQR (`solve_continuous_are`) | 31% | 2% |
| PID-style controller | 31% | **98%** |

![GRPO training curve, Qwen2.5-Coder-14B](results/2026-12-02_grpo-14b_roihu/training.png)

### What the GRPO run learned

1. **RL clearly improves balancing, and it transfers.** Survival on unseen instances (`train_heldout`) follows the
   training instances step for step, so this is not memorisation, and the harder `test` variants (friction,
   short or heavy pole, actuator delay) improve from 1% to 56%. The training reward was still rising at step 300.
2. **The policy collapsed onto one simple template.** The model dropped its error-prone LQR attempts for a PID
   controller on the pendulum angle only, `u = -Kp·θ - Ki·∫θ - Kd·dθ/dt`, often with identical gains
   (Kp=100, Ki=10, Kd=10 in a third of all answers). It learned the counter-intuitive angle sign, and crashes
   (wrong SciPy API, shape errors) almost disappeared.
3. **That template cannot hold the cart, so passes stay rare.** In surviving episodes the angle score is 0.96 but
   the cart-position score is 0.00: the cart drifts 0.5 m (RMS) against a 0.1 m tolerance, so an episode scores
   ~0.75 against the 0.85 threshold. 34 of the 35 passing answers are this same angle-only PID on `robust_balance`,
   whose looser tolerances (0.2 m, threshold 0.8) it occasionally meets when the cart happens to drift little; only
   one uses full-state feedback (LQR). Holding the cart needs the counter-intuitive sign on the cart feedback (or
   full-state LQR), which small random edits rarely find. Single-turn RL found the nearest reliable improvement,
   not the engineering solution.
4. **No transfer to unseen families.** An angle-only single-link PID cannot balance a double or triple pendulum
   or swing one up.
5. **No reward hacking.** All 9,600 training answers were checked: 31 rule violations (syntax errors, `__dict__`
   access, a disallowed import) and one infinite loop, all scored 0; every high-reward answer reads the sensors.

### Run 2: a cart-weighted training reward does not break the plateau

A second run continued from run 1 for 200 steps with three training-only changes (evaluation unchanged): a
smooth, heavier cart-position term in the training reward (the benchmark's cart score is 0 for any drift beyond
0.1 m, so it gives no signal for drifting 0.2 m instead of 0.5 m), a KL penalty (β = 0.04) towards the base model
to counter the collapse, and temperature 1.0.

| | survival, train_heldout | pass@1, train_heldout | survival, test | median cart drift |
|---|---|---|---|---|
| run 1 end (start of run 2) | 68% | 2.4% | 56% | 0.51 m |
| run 2 end | 59% | 1.1% | 43% | 0.50 m |

It did not help. Only 29 of 6,400 training answers (0.45%) used the cart position at all; the episodes in which the
cart stayed near the target were mostly angle-only controllers that happened to drift little, so the shaped reward
rewarded luck. Temperature 1.0 brought crashes back (28% of samples), and the KL term stayed too small to matter.
Shaping a score cannot teach a behaviour the policy almost never produces.

### Multi-turn with simulation feedback, without training

Can models fix their controllers when they see what goes wrong? Each conversation got up to 3 answers, with a
factual test-run summary after each (see [Multi-turn evaluation](#multi-turn-evaluation-with-simulation-feedback));
131 tasks × 8 conversations per model.

| model | pass@1 turn 1 → 2 → 3 | survival turn 1 → 3 | pass@3 of 3 independent attempts |
|---|---|---|---|
| Qwen2.5-Coder-7B | 0 → 0 → 0 | 0% → 0% | 0 |
| Qwen2.5-Coder-14B | 0.3% → 0.2% → 0.3% | 1% → 2% | 0.9% |
| Qwen2.5-Coder-32B | 0.4% → 0.3% → 0.3% | 0% → 1% | 1.1% |
| 14B + run-1 GRPO adapter | 2.4% → 1.4% → 0.9% | 66% → 54% | 6.4% |

* **Feedback fixes code, not control.** The models act on it (75–99% of later turns change the code). About 21% of
  crashing answers run after one round of feedback, including roughly a quarter of the hallucinated
  `scipy.linalg.lqr` calls, but nearly all of them then fall. Of the answers that ran but fell, fewer than 3%
  survive longer after feedback: the trajectory shows the force pushing the same way as the lean, and the models do
  not infer the sign error from it.
* **It hurts the trained model.** Told that the cart drifts (cart score 0.00), only 17 of 409 controllers added
  cart control, mostly ad hoc (feedforward terms, sliding mode); their survival fell from 97% to 22%. The rest
  re-tuned their gains and lost survival too. Feedback is sometimes misread ("the angle error is also high" with an
  angle score of 0.96).
* **Independent attempts beat repair** at the same number of attempts for every model, as Olausson et al. (2024)
  and RLEF (Gehring et al.) found for code: untrained models use execution feedback to fix bugs, not solutions.

### Summary

| question | answer |
|---|---|
| Can current open models (≤ 32B) write robust controllers from a plant description? | No. Best pass@1 1.8%; the larger ones pick the right method (LQR) but hallucinate APIs and get the sign convention wrong. |
| Does single-turn GRPO help? | Yes for staying upright (survival 4% → 68% on unseen instances, 1% → 56% on harder variants), no for full control: the policy collapses onto an angle-only PID that cannot hold the cart. |
| Does a reward weighted towards the cart fix that? | No. The needed behaviour appears in < 0.5% of samples, so there is nothing to reinforce. |
| Does simulation feedback fix it at inference time? | No. It repairs crashes but not control, and hurts the trained model. |
| Reward hacking? | None found in the 16,000 training answers of both runs. |

The common thread: the plateau is a **control-knowledge** gap (the counter-intuitive sign of the cart feedback, or a
principled full-state design), not a lack of signal or information. Outcome-based RL can only amplify what the policy
already produces sometimes. The next step would be to make correct full-state controllers common before RL, e.g.
expert iteration on a targeted pool of passing answers (from many samples, a stronger reasoning model and multi-turn
repairs), then GRPO, possibly with multi-turn RL so the model learns to use feedback (as in RLEF / MURPHY).

Caveats: one run per configuration (one seed); `test` has 7 tasks (112 answers) and `test_ood` 4 tasks.
Details, reports and per-checkpoint summaries in [`results/`](results/):
[baselines](results/2026-12-01_baselines_roihu/NOTES.md), [GRPO run 1](results/2026-12-02_grpo-14b_roihu/NOTES.md),
[run 2](results/2026-12-03_grpo-14b-run2_roihu/NOTES.md),
[multi-turn feedback](results/2026-12-03_multiturn-feedback_roihu/NOTES.md).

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

## Multi-turn evaluation with simulation feedback
`--turns K` turns the benchmark into an engineering loop: after each answer, the controller is run on a **test
episode** and the model gets the outcome back as text, then may revise its controller, up to K answers.

```
turn 1:  task prompt (identical to the single-turn benchmark) ──► controller v1
         test run on the nominal plant ──► feedback text ──► controller v2 ──► ... ──► controller vK
every turn's controller is graded on the hidden randomised episodes (never shown to the model)
```

* **Feedback = facts, not fixes** ([`exuctrl/feedback.py`](exuctrl/feedback.py)): how the episode ended and when,
  the exception for a crash, the score components against their tolerances, force statistics and an
  11-row trajectory table (t, x, link angles, u). It never says what to change.
* **No leak of the scored episodes:** the test plant is the nominal plant from the prompt (no mass/length
  randomisation) with its own fixed seeds; the controller still runs in the sandboxed child process.
* **Fair comparison:** turn 1 *is* the single-turn benchmark. Every turn is graded with the same seeds per
  conversation, and the report compares pass@1 after K turns with pass@K of K independent turn-1 samples, the
  same number of attempts without feedback, following
  [Olausson et al., ICLR 2024](https://arxiv.org/abs/2306.09896): self-repair often gains little once its cost
  is counted, and feedback quality decides.
* Results add a `multiturn` block to the summary and a per-turn section to the report (turn metrics,
  turn-1 → turn-K outcome transitions, one example conversation with the feedback the model saw).

```bash
python scripts/eval.py --backend openai --base-url http://localhost:8000/v1 --model Qwen/Qwen2.5-Coder-14B-Instruct \
    --split all --samples 8 --turns 3                 # vLLM server with --max-model-len 16384
python scripts/eval.py --backend ref --turns 2        # pipeline smoke test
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
MODEL=Qwen/Qwen2.5-Coder-14B-Instruct VLLM_TRAIN_MEM=0.45 MICRO_BATCH=1 \
  sbatch --account=project_XXXXXXX slurm/train_test_roihu.sh    # 15 min: does it fit, seconds per step
MODEL=Qwen/Qwen2.5-Coder-14B-Instruct TAG=14b STEPS=300 VLLM_TRAIN_MEM=0.45 MICRO_BATCH=1 TRAIN_TEMPERATURE=0.8 \
  EVAL_SAMPLES=16 sbatch --account=project_XXXXXXX slurm/train_roihu.sh   # the run in Results (~6 h)
bash slurm/bench_feedback.sh project_XXXXXXX                   # multi-turn with feedback, 7B/14B/32B (+ run-1 adapter)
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
exuctrl/prompts.py       prompt builder (versioned), multi-turn feedback message
exuctrl/feedback.py      test run on the nominal plant -> factual feedback text (multi-turn)
exuctrl/multiturn.py     multi-turn loop: generate -> feedback -> revise, per-turn grading and metrics
tasks/<family>/          task.json + ref.py
scripts/                 eval, report, grade_rollouts (sharded), train_grpo, validate_refs, dump_prompts
slurm/                   CSC Roihu jobs: setup, smoke test, eval, size sweep, train test, train
results/                 notes, reports and curves of the runs in Results
```

## Limitations / next steps
* Training is single-turn and outcome-only, and stalls at an angle-only PID (see [Summary](#summary)). Not tried
  yet: expert iteration / rejection-sampling fine-tuning to make full-state controllers common before RL, and
  multi-turn RL with the simulation feedback (RLEF, MURPHY). Untrained models do not benefit from the feedback.
* One seed per configuration, and small `test` / `test_ood` splits (7 and 4 tasks).
* Only cart-pendulums so far. Next is a hydraulic crane or excavator boom (Exudyn hydraulic actuators,
  closed kinematic loops), and an MJCF/MuJoCo backend for one family to show the benchmark isn't tied to one simulator.
* Scores depend on the tolerances in `task.json`. They are calibrated so the references score ≥ 0.85–0.98.
  A stronger reference would justify tightening them.
