# Run comparison: `full_history` -> `file`

Baseline (A): `full_history` (agent `memory-full-history`). Candidate (B): `file` (agent `memory-file`). Tasks compared: 20.

Run B is 20.0 points higher in success rate (95% interval [+5.0, +40.0] points, paired bootstrap over tasks). The interval excludes zero, so the change is unlikely to be noise at this sample size. Majority-vote flips: 0 pass to fail, 4 fail to pass (exact McNemar p = 0.125).

## Metric deltas (B minus A)

| Metric | A | B | Delta [95% interval] | Significant |
| --- | --- | --- | --- | --- |
| success_rate | 0.0% | 20.0% | +20.00 pts [+5.00, +40.00] | yes |
| score | 69.8% | 60.3% | -9.50 pts [-22.00, +3.17] | no |
| steps_per_task | 5.85 | 5.85 | +0.00 [+0.00, +0.00] | no |
| cost_usd_per_trial | $0.0000 | $0.0000 | +0.00 [+0.00, +0.00] | no |
| latency_ms | 11.69 | 134.49 | +122.80 [+104.10, +140.59] | yes |
| answer_support | 1.00 | 0.61 | -0.39 [-0.52, -0.25] | yes |
| memories | 0.00 | 5.55 | +5.55 [+4.65, +6.45] | yes |
| reader_accuracy | 0.68 | 0.60 | -0.07 [-0.20, +0.05] | no |
| stale_leak | 1.00 | 0.12 | -0.88 [-0.98, -0.77] | yes |
| tokens_injected | 362.15 | 31.71 | -330.44 [-342.05, -320.60] | yes |
| updated_fact_accuracy | 0.00 | 0.56 | +0.56 [+0.38, +0.73] | yes |
| tool_error_rate | 0.0% | 0.0% | +0.00 pts [-3.18, +3.18] | no |

## Pass to fail (regressions): 0

None.

## Fail to pass (fixes): 4

| Task | Category | A passed | B passed |
| --- | --- | --- | --- |
| s03_phd_student | dev | 0/1 | 1/1 |
| s05_freelance_illustrator | dev | 0/1 | 1/1 |
| s07_backend_developer | dev | 0/1 | 1/1 |
| s08_language_learner | dev | 0/1 | 1/1 |

## Pass rate changed without a flip: 0

None.
