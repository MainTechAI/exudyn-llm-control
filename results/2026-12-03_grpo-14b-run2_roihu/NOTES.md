# GRPO run 2 on Qwen2.5-Coder-14B: cart-position reward + KL, continued from run 1 (Roihu, 2026-12-03)

- Code: commit `e5c61ec`, Slurm job 3626953, one GH200, ~44 s/step.
- Continued from run 1's final adapter (`--init-adapter outputs/grpo-14b/final`), 200 more steps.
- Changes vs run 1 (training only; evaluation unchanged):
  - `--train-reward cart`: surviving episodes scored 0.3 + 0.7·(0.5·exp(-rms_x / 2·x_tol) + 0.3·s_angle + 0.2·s_du)
    instead of the benchmark's 0.5 + 0.5·(0.4·s_x + 0.4·s_angle + 0.2·s_du), where s_x is 0 beyond 0.1 m drift.
  - `--beta 0.04`, KL towards the base model (TRL's reference adapter copy zeroed, `--kl-ref base`).
  - temperature 1.0 (run 1: 0.8).
- Baseline = run 1's final evaluation (same settings).

## Result: no improvement; worse than run 1's end point

| | train_heldout survival | train_heldout pass@1 | test survival | median cart drift (surviving, train_heldout) | LQR answers |
|---|---|---|---|---|---|
| run 1 end (start) | 68% | 2.4% | 56% | 0.51 m | 2% |
| run 2 step 50 | 41% | 1.3% | 29% | 0.49 m | 3% |
| run 2 step 100 | 50% | 1.4% | 47% | 0.48 m | 2% |
| run 2 step 150 | 54% | 2.6% | 39% | 0.50 m | 2% |
| run 2 end | 59% | 1.1% | 43% | 0.50 m | 3% |

During training: benchmark score of the samples 0.10 → 0.12, survival 12% → 14%, cart drift flat (0.43-0.61 m),
KL 0.01-0.02, code errors 28% (run 1's last steps at T=0.8: ~12%).

## Why it did not work

1. **The cart signal was mostly luck.** 354 of 6400 training answers had an episode with cart RMS < 0.15 m, but
   only 29 of them (0.45% of all answers) use the cart state in their control law. The rest are the same
   angle-only PID that happened to drift little (initial conditions). The shaped reward therefore mostly rewarded
   noise, and the genuine cart controllers were too rare to be reinforced.
2. **Temperature 1.0 hurt.** From a policy tuned at 0.8, sampling at 1.0 brought crashes back (28%) and garbled
   outputs (86 syntax errors vs a handful in run 1), so most groups compared broken answers. The step-50 eval
   dropped from 68% to 41% survival and only partly recovered.
3. **The KL penalty was too weak to matter** (KL ~0.01-0.02); LQR did not come back (2-3% of answers), PID stayed at 95%.

No reward hacking: 101 rule violations (86 syntax errors, disallowed imports `scipy.optimize`/`control`,
`locals`/`globals`), 2 infinite loops, 1 garbled answer that drifted into unrelated file-hashing code
(caught as a syntax error); all scored 0. All 47 answers with reward > 0.8 read the observation.

## Takeaway

With outcome-only, single-turn RL from this model, cart-position feedback with the right sign is too rare
(< 0.5% of samples) to be learned, and shaping the score cannot fix a behaviour the policy almost never produces.
Next options: expert iteration / rejection-sampling fine-tuning on the model's own rare correct answers before
GRPO, or the multi-turn `simulate()` setup where the model sees its cart drifting.
