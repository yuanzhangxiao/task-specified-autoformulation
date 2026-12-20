# Independent synthetic checks on three related systems

20 December 2026. This checks the [same entry point and training choice](PHASE_C_SHARED_GRAPH_CHOICE.md)
on other mathematical systems. The examples were designed after seeing
the public panel. They are checks of the implementation and related-family
transfer. Their structures were chosen to exercise three supported classes.
They provide little evidence for arbitrary unseen mathematical families.

The evaluation harness defines all three ODEs in
[`scripts/graph_transfer_check.py`](../scripts/graph_transfer_check.py).
It passes only prose and eight training events to the constructor.
It then sends four new initial-value and driving schedules per system to
the already fitted model. It seals all the numerical predictions before
generating reference answers for those four cases. It checks each system
twice, changing channel names, doubling the clock, halving inputs and
multiplying output levels by four. The single-output prompts also paraphrase
the mechanism wording. The two-output prompt changes names only in its prose.

| Generating system | Earlier choice | New alternative | Training choice | Mean NMSE on four requests |
|---|---:|---:|---|---:|
| Coupled stores with logistic gain | 0.019578 | 0.00000753 | Balance | 0.00000753 |
| Driven Stuart–Landau oscillator | 0.979078 | 0.184354 | Earlier self-excited loop | 0.005219 |
| Delayed rational response | 0.001415 | 0.016720 | Existing response | 0.001415 |

“Earlier choice” means the previous forecast-all procedure. The new alternative
for the oscillator is the version with a lagged inhibitor. The intermediate
self-excited loop fit better here. The compact model likewise would have
increased error on the rational response. The shared training rule kept the
better of these options in both cases. These comparisons use equal schedules,
not equal amounts of computation. The procedure produced numerical forecasts
for all 24 requests, representing 12 distinct synthetic trajectories.

After unit conversion the maximum change in selected predictions was
zero on the storage and oscillation checks, and under 1.1e-11 output units
on the response check. Repeating with three workers in place of two reproduced
the same prediction and score records.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.graph_transfer_check --root "$CHECK_ROOT" --workers 2
```

Prediction record `a21d98579a0227e11b8f94dbc6a3dbd17e4b8dbebc50b835f078fb65e742e470`.
Score record `62fd66a141c4937227853e0ce380271356fffae5ba2742aaa95d013917b40e8a`.
