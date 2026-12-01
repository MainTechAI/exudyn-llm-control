# GRPO on Qwen2.5-Coder-14B-Instruct, 300 steps (CSC Roihu, 2026-12-02)

- Code: commit `9cad54a`, Slurm job 3618845, one GH200. `slurm/train_roihu.sh` with
  `STEPS=300 VLLM_TRAIN_MEM=0.45 MICRO_BATCH=1 TRAIN_TEMPERATURE=0.8 EVAL_SAMPLES=16`
- Training: LoRA r16, lr 1e-5, 8 completions x 4 prompts per step, 4 episodes per grade, beta 0, vLLM colocate,
  ~37 s/step. Train tasks: 200 generated instances each of balance, track, robust_balance.
- Evals: 131 tasks x 16 samples, 8 episodes each, temperature 0.7, prompt v1.
  `train` = generated instances also used in training (g0-g19), `train_heldout` = unseen instances (g200-g219).
- Adapter: on Roihu at `outputs/grpo-14b/final` (checkpoints 50-300 kept).

## Learning curve (episode survival / mean reward)

| | train | train_heldout | test | test_ood |
|---|---|---|---|---|
| base | 3% / 0.034 | 4% / 0.037 | 1% / 0.013 | 0% / 0.001 |
| step 50 | 2% / 0.040 | 2% / 0.035 | 5% / 0.067 | 0% / 0.010 |
| step 100 | 2% / 0.051 | 2% / 0.049 | 3% / 0.047 | 0% / 0.014 |
| step 150 | 16% / 0.149 | 16% / 0.151 | 9% / 0.102 | 0% / 0.014 |
| step 200 | 47% / 0.372 | 47% / 0.377 | 38% / 0.313 | 0% / 0.008 |
| step 250 | 57% / 0.446 | 58% / 0.456 | 51% / 0.395 | 0% / 0.007 |
| **step 300** | **67% / 0.518** | **68% / 0.531** | **56% / 0.438** | 0% / 0.008 |

pass@1 (episode score ≥ 0.85 needed): train_heldout 0.8% → 2.4%, test 0% → 0%.
Training reward was still rising at step 300 (not converged).

## Findings

- **Real, transferable improvement in balancing.** train_heldout tracks train almost exactly (no memorisation),
  and the hand-made harder test variants (friction, short/heavy pole, delay) go from 1% to 56% survival.
- **Crashes gone:** init/load/runtime errors 1265/2096 → 77/2096. The hallucinated `scipy.linalg.lqr` disappears.
- **Policy collapse onto one template.** The model abandoned LQR (`solve_continuous_are` 654 → 48 answers) for a
  PID controller on the pendulum angle only (98% of answers; identical gains Kp=100, Ki=10, Kd=10 in 672 answers):
  `u = -Kp*th - Ki*∫th - Kd*dth/dt` with a finite-difference derivative.
  - The angle sign is correct (the counter-intuitive convention was learned).
  - The cart position is computed but not used, so the cart drifts: in surviving episodes median s_angle 0.96,
    s_du 0.60, **s_x 0.00** (RMS cart error 0.51 m vs 0.1 m tolerance). Episode score ≈ 0.75 < 0.85 pass threshold.
  - Failed episodes now end at the rail limit more often (cart_limit 6% → 23% of failures).
  - The 35 passing answers: 34 are this same angle-only PID on `robust_balance` (looser tolerances: x_tol 0.2 m,
    pass threshold 0.8, met when the cart happens to drift little); 1 is an LQR with full-state feedback.
- **No transfer to unseen families** (double/triple pendulum, swing-up stay at ~0): an angle-only single-link PID
  cannot balance those.
- **No reward hacking.** 9600 training answers checked: 31 rule violations (syntax errors, `__dict__`, a disallowed
  import), one `while True` timeout, all reward 0. Every answer with reward > 0.8 reads the observation.

## Interpretation

GRPO found the nearest reliable improvement: a simple angle-only PID survives far more often than the model's
error-prone LQR attempts, so the policy moved there. Holding the cart at the target needs cart-position feedback with
the counter-intuitive sign (or full-state LQR); small edits of the PID template with the intuitive sign destabilise
the plant, so they are rarely rewarded. The remaining gap (0.75 → 0.85 per episode) is exactly this reasoning step.
