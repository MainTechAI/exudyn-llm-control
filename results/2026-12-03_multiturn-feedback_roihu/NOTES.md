# Multi-turn evaluation with simulation feedback, phase A (no training), CSC Roihu, 2026-12-03

- Code: commit `2a20414`, `slurm/bench_feedback.sh` (jobs 3660820-3660823), one GH200 each, vLLM, prompt v1,
  feedback v1. All 131 tasks x 8 conversations x 3 turns. After turns 1 and 2 the model sees a factual
  test-run summary on the nominal plant (outcome, timing, errors, score components, trajectory table).
  Every turn is graded on hidden randomised episodes (same seeds within a conversation).
- Equal-attempts baseline: pass@3 of 3 independent turn-1 samples (Olausson et al., ICLR 2024).

## Result: feedback does not help on average; for the GRPO model it hurts

| model | pass@1 turn 1 → 2 → 3 | episode survival turn 1 → 3 | mean reward turn 1 → 3 | pass@3, 3 independent attempts |
|---|---|---|---|---|
| Qwen2.5-Coder-7B | 0 → 0 → 0 | 0% → 0% | 0.009 → 0.011 | 0 |
| Qwen2.5-Coder-14B | 0.3% → 0.2% → 0.3% | 1% → 2% | 0.017 → 0.025 | 0.9% |
| Qwen2.5-Coder-32B | 0.4% → 0.3% → 0.3% | 0% → 1% | 0.016 → 0.024 | 1.1% |
| 14B + run-1 GRPO adapter | 2.4% → 1.4% → 0.9% | 66% → 54% | 0.515 → 0.422 | 6.4% |

Models do act on the feedback: 75-99% of later turns change the code.

## What feedback fixes and what it does not

- **Crashes get repaired.** 14B: 21% of crashing turn-1 answers run at turn 2 (43 of 198 hallucinated
  `scipy.linalg.lqr` calls fixed); 32B: 21% (48 of 193). Nearly all of them then *fall* instead of crashing:
  the code is fixed, the control is still wrong.
- **Wrong control does not get repaired.** Of the turn-1 answers that ran but let the pendulum fall, only 6/370
  (14B) and 9/341 (32B) survive longer at turn 2; 31 and 64 start crashing. The trajectory shows the force
  pushing the same way as the lean, but the models do not diagnose the sign error from it.
- **The GRPO model degrades.** Of 409 controllers that survived the test run (told: cart score 0.00, cart drifts),
  only 17 added cart feedback; their hidden-episode survival fell from 0.97 to 0.22. The additions are mostly
  ad hoc (feedforward "desired acceleration" terms, sliding mode, a computed position error left out of u); rarely
  `+K·(x - target)` with the correct, counter-intuitive sign, which works (robust_balance/t1: 0.62 → 1.00).
  The 379 that stayed angle-only re-tuned their gains and lost survival (0.99 → 0.87).
- **Feedback is partly misread.** Example: "the link angle error is also high" when the angle score was 0.96.

## Interpretation

Consistent with RLEF (Gehring et al.) and Olausson et al.: without training, models use execution feedback to
fix code errors but not to improve the underlying solution, and independent resampling beats repair at an equal
number of attempts. Here the bottleneck is control knowledge (the cart-feedback sign, a principled design such as
LQR), which a factual trajectory does not supply. Feedback is still useful as a tool: it reliably turns crashes into
running controllers, and occasionally produces a correct cart loop, so multi-turn conversations are a source of
rare good answers for expert iteration, and a natural environment for training a model to use feedback.
