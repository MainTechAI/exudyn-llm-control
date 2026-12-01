# Baselines, prompt v1 (CSC Roihu, 2026-12-01)

All 71 tasks (60 generated train + 7 test + 4 test_ood), 8 samples per task, temperature 0.7, 8 randomised
episodes per answer, vLLM generation on one GH200, grading on 64 Grace cores (`slurm/eval_roihu.sh`).
Coder models: max 2048 tokens. Qwen3 with thinking: max 12000 tokens (16384 context).
Note: the 0.5B-7B runs were graded before error messages were recorded, so their reports have no error table.

| model | mean reward | pass@1 | pass@4 | answers that run | episodes survived | groups with reward spread > 0.05 | generation time |
|---|---|---|---|---|---|---|---|
| Qwen2.5-Coder-0.5B | 0.001 | 0 | 0 | 37% | 0% | – | 45 s |
| Qwen2.5-Coder-1.5B | 0.002 | 0 | 0 | 73% | 0% | – | 30 s |
| Qwen2.5-Coder-3B | 0.003 | 0 | 0 | 70% | 0% | – | 46 s |
| Qwen2.5-Coder-7B | 0.011 | 0 | 0 | 93% | 0.5% | 17/71 | 39 s |
| Qwen2.5-Coder-14B | 0.047 | 0.009 | 0.035 | 96% | 5% | 38/71 | 95 s |
| Qwen2.5-Coder-32B | 0.014 | 0 | 0 | 99% | 1% | 32/71 | 198 s |
| Qwen3-8B (thinking) | 0.015 | 0.009 | 0.035 | 38% | 1% | 13/71 | 46 min |
| Qwen3-14B (thinking) | 0.038 | 0.018 | 0.067 | 95% | 2% | 48/71 | 100 min |

A do-nothing controller (u = 0) falls after 20-45 steps (0.4-0.9 s) and scores about 0.02 per episode.

## Findings

- Nobody solves the task reliably. All passes are on `balance`, `robust_balance` and `track`; nothing comes close on
  `double_balance`, `triple_balance` or `swing_up`.
- The larger models choose the right method (LQR) but fail on the details:
  - API: `scipy.linalg.lqr` (does not exist) is the most common crash for 14B/32B; also `place_poles` from the wrong
    module, wrong matrix shapes (`Matrix a and b should have the same number of rows`, 1-D B arrays).
    Every passing 14B answer uses `scipy.linalg.solve_continuous_are` correctly.
  - Signs: controllers that run fall after a median 24-29 steps, faster than doing nothing (20-45): the feedback
    pushes the wrong way. This is the sign-convention trap the benchmark is built around (a positive angle leans
    towards negative x).
- Small models (0.5B-7B) mostly crash on plain Python bugs, e.g. updating controller state without `nonlocal`.
- Qwen3-8B with thinking runs out of tokens in 51% of answers (still reasoning at 12000 tokens).
  Qwen3-14B finishes almost always and has the most pass@1, but generation takes 100 min per benchmark.
- 32B is worse than 14B (55% init errors vs 49%), a real difference at 568 answers.
- No reward hacking: violations are `locals()`, `getattr`, `__dict__`, syntax errors; all score 0.

## Choice for GRPO

Qwen2.5-Coder-14B: highest mean reward, mixed success within groups (38/71), and its failures are often one fixable
mistake away from a passing answer. Thinking models are too slow to train with 12k-token completions.
