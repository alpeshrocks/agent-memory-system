# Run comparison: `file` -> `vector_bge`

Baseline (A): `file` (agent `memory-file`). Candidate (B): `vector_bge` (agent `memory-vector-fastembed`). Tasks compared: 20.

Run B is 15.0 points higher in success rate, but the 95% interval [+0.0, +30.0] points includes zero: the change is not distinguishable from noise with 20 tasks. Add trials or tasks before acting on it. Majority-vote flips: 0 pass to fail, 3 fail to pass (exact McNemar p = 0.25).

## Metric deltas (B minus A)

| Metric | A | B | Delta [95% interval] | Significant |
| --- | --- | --- | --- | --- |
| success_rate | 20.0% | 35.0% | +15.00 pts [+0.00, +30.00] | no |
| score | 60.3% | 70.3% | +10.00 pts [+4.17, +17.50] | yes |
| steps_per_task | 5.85 | 5.85 | +0.00 [+0.00, +0.00] | no |
| cost_usd_per_trial | $0.0000 | $0.0000 | +0.00 [+0.00, +0.00] | no |
| latency_ms | 134.49 | 421.03 | +286.54 [+178.43, +471.33] | yes |
| answer_support | 0.61 | 0.71 | +0.10 [+0.04, +0.18] | yes |
| memories | 5.55 | 5.55 | +0.00 [+0.00, +0.00] | no |
| reader_accuracy | 0.60 | 0.66 | +0.06 [-0.01, +0.14] | no |
| stale_leak | 0.12 | 0.12 | +0.00 [+0.00, +0.00] | no |
| tokens_injected | 31.71 | 54.40 | +22.69 [+18.53, +27.09] | yes |
| updated_fact_accuracy | 0.56 | 0.63 | +0.07 [+0.00, +0.15] | no |
| tool_error_rate | 0.0% | 0.0% | +0.00 pts [-3.18, +3.18] | no |
| cost_per_success_usd | $0.0000 | $0.0000 | +0.00 | n/a |

## Pass to fail (regressions): 0

None.

## Fail to pass (fixes): 3

| Task | Category | A passed | B passed |
| --- | --- | --- | --- |
| s02_home_cook | dev | 0/1 | 1/1 |
| s04_marathon_runner | dev | 0/1 | 1/1 |
| s06_new_parent | dev | 0/1 | 1/1 |

## Pass rate changed without a flip: 0

None.
