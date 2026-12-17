# Run comparison: `file` -> `graph`

Baseline (A): `file` (agent `memory-file`). Candidate (B): `graph` (agent `memory-graph`). Tasks compared: 20.

Run B is 5.0 points higher in success rate, but the 95% interval [+0.0, +15.0] points includes zero: the change is not distinguishable from noise with 20 tasks. Add trials or tasks before acting on it. Majority-vote flips: 0 pass to fail, 1 fail to pass (exact McNemar p = 1).

## Metric deltas (B minus A)

| Metric | A | B | Delta [95% interval] | Significant |
| --- | --- | --- | --- | --- |
| success_rate | 20.0% | 25.0% | +5.00 pts [+0.00, +15.00] | no |
| score | 60.3% | 61.2% | +0.83 pts [+0.00, +2.50] | no |
| steps_per_task | 5.85 | 5.85 | +0.00 [+0.00, +0.00] | no |
| cost_usd_per_trial | $0.0000 | $0.0000 | +0.00 [+0.00, +0.00] | no |
| latency_ms | 134.49 | 44.37 | -90.11 [-104.95, -73.83] | yes |
| answer_support | 0.61 | 0.62 | +0.01 [+0.00, +0.03] | no |
| memories | 5.55 | 5.55 | +0.00 [+0.00, +0.00] | no |
| reader_accuracy | 0.60 | 0.60 | +0.00 [-0.03, +0.03] | no |
| stale_leak | 0.12 | 0.12 | +0.00 [+0.00, +0.00] | no |
| tokens_injected | 31.71 | 32.13 | +0.42 [-0.03, +1.20] | no |
| updated_fact_accuracy | 0.56 | 0.56 | +0.00 [+0.00, +0.00] | no |
| tool_error_rate | 0.0% | 0.0% | +0.00 pts [-3.18, +3.18] | no |
| cost_per_success_usd | $0.0000 | $0.0000 | +0.00 | n/a |

## Pass to fail (regressions): 0

None.

## Fail to pass (fixes): 1

| Task | Category | A passed | B passed |
| --- | --- | --- | --- |
| s06_new_parent | dev | 0/1 | 1/1 |

## Pass rate changed without a flip: 0

None.
