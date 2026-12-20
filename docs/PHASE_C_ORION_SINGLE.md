# Single-event deletion study for the signed feedback graph

## Protocol fixed before fitting

Use the same historical lagged-inhibitor v4 constructor on each complement
obtained by removing exactly one public training event. Preserve event order.
An ID determines membership and the output directory only. Recompute the public
role gate, evidence for sustained oscillations, scales, matched-start decay and
all shared parameters independently on each complement. Use the original whole
event gate when available, and its already registered constant-segment
extension otherwise. Use the original stable model and all its path budgets
and mesh and stress checks. No warm start, extra optimization, change of family
or selection across omissions. Preserve missing fits or failed trajectories.

Seal all training receipts first. Forecast each omitted response from its
supplied initial observation and interpolated input only. Seal all predictions
before accuracy or phase scoring. After the lock, compare each event to both
historical 12-event fits and the historical 16-event calibration using the
original stable v4 endpoint in each case. Inspect individual results and
compute the mean, median and maximum of post-start event MSEs. Report both
the usual normalization by each fitting subset's output variance and one
common denominator, the variance across all public training readings including
starts. The latter is retrospective and never enters a single-event fit.
Reproduce forecast curves with independent DOP853 integration. Use the first
global maximum and minimum after the initial reading for signed timing errors,
recognizing that changing cycle dominance can change the extremum index.

This is a controlled development comparison on previously examined training
events. The all-event curve includes each outcome during fitting. The three
other omitted events change together, and the change of sample may also move
the optimizer into another basin. No causal attribution to any one other
event, global optimum claim or use of official evaluation splits.

## Reuse and independent checks

The official validation and test files are outside this study. The historical
controls are the original stable v4 models authenticated by
[the within-family control](PHASE_C_ORION_IDENTIFY.md). Neither the extra
restarts nor the full-informed diagnostic from that study can supply a
starting point. Only the comparison stage reads the archived curves and
controls, and it requires the original stable predictions to match exactly.
The public record ordering is retained. The original numerical fitter
subsequently sorts by the observed trajectories, independently of names.

```bash
set -euo pipefail
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
X=output/automatic-construction-20261220
PUBLIC=artifacts/phase-c-development-final-v2/public/phase_c_alien_device_unknown_device_mechanism_canonical_functional_hard_reset_v1
ROOT=output/orion-single-20261220/panel
.venv/bin/python -m scripts.orion_single.train --root "$ROOT" --public "$PUBLIC" --workers 3
.venv/bin/python -m scripts.orion_single.panel issue --root "$ROOT" --public "$PUBLIC"
for STEP in score verify; do
  .venv/bin/python -m scripts.orion_single.panel "$STEP" --root "$ROOT" \
    --public "$PUBLIC" --controls output/orion-identify-20261220/panel \
    --v4 output/orion-cycles-20261220/panel --grouped "$X/schedule-extrapolation" \
    --segments "$X/plateau-supplement"
done
```

To reuse the sealed parent fit for one event, set the public directory,
panel root and omitted event ID in the following snippet. Reading a fit uses
no external predictions.

```python
from scripts.graph_release.release import packet
from scripts.orion_grouped import cold
from scripts.orion_single.train import complements

rows = complements(packet(public)[1])[event_id]
result = cold.read(root / "fits" / event_id / "v4", rows, "v4")
model = result["model"]
```

Training checkpoints bind the entire model history. A changed subset,
different numerical runtime or altered stage fails verification. The driver
can resume interrupted fits. The scoring stage can resume per event after
the forecast seal. Verification repeats every numerical check and compares
the result with its previous receipt.

## Results

**Omitting the negative pulse alone reproduces the large timing error.**
The historical lagged-inhibitor graph fitted to the other 15 events
peaks at time 22.3 on train_002, against 39.9 observed. Its maximum is
2.193 against 0.307. Restoring the other three trajectories changes the
error, but the phase failure remains. On train_008 the largest measured
and predicted values both occur near startup. Their times differ by just
0.1, while the signed mean error is +3.013 output units over the response.
A peak-timing score alone misses this failure.

All conditions cover all 16 events. The common denominator uses the square
of 3.831815442, the standard deviation of all public training observations,
only after the forecasts are fixed.

| v4 fit | Mean, common | Median | Worst | Mean, subset-specific |
|---|---:|---:|---:|---:|
| 12 events, ordinary | 0.37324 | 0.12989 | 2.22569 | 0.39611 |
| 12 events, command groups | 0.47322 | 0.14036 | 2.50341 | 0.50177 |
| 15 events, omit one | 0.35157 | 0.14534 | 1.97827 | 0.35454 |
| 16 events, in-sample calibration | 0.06204 | 0.03550 | 0.25514 | 0.06204 |

Training on 15 improves the common-scale mean by 5.8% relative to the
ordinary split and 25.7% relative to grouped commands. The median is
slightly worse than both. It improves 9/16 individual responses over
ordinary omission and 11/16 over grouped omission. Six improve over both,
and two deteriorate relative to both. The two largest errors, train_002
and train_008, contribute 50.0% of the total single-omission loss.
The records overlap across comparisons. These are descriptive paired
changes, with no independence or significance claim.

### All event losses on the common scale

| Event | 12 ordinary | 12 grouped | 15 single | 16 in sample |
|---|---:|---:|---:|---:|
| train_000 | 0.01027 | 0.05042 | 0.02364 | 0.01773 |
| train_001 | 0.11561 | 0.40261 | 0.33356 | 0.03960 |
| train_002 | 2.22569 | 2.50341 | 1.97827 | 0.03168 |
| train_003 | 0.03094 | 0.06227 | 0.08598 | 0.04447 |
| train_004 | 0.06724 | 0.07938 | 0.15370 | 0.06785 |
| train_005 | 0.07322 | 1.05467 | 0.39946 | 0.13894 |
| train_006 | 0.16667 | 0.20134 | 0.13697 | 0.01497 |
| train_007 | 0.77923 | 0.34251 | 0.63687 | 0.05222 |
| train_008 | 0.78974 | 1.67648 | 0.83461 | 0.03652 |
| train_009 | 0.01344 | 0.04382 | 0.02659 | 0.01588 |
| train_010 | 0.14417 | 0.03754 | 0.02066 | 0.01618 |
| train_011 | 0.60155 | 0.60976 | 0.45638 | 0.25514 |
| train_012 | 0.56864 | 0.38496 | 0.43137 | 0.19148 |
| train_013 | 0.26302 | 0.02099 | 0.05970 | 0.03449 |
| train_014 | 0.06495 | 0.05341 | 0.02364 | 0.01773 |
| train_015 | 0.05745 | 0.04792 | 0.02364 | 0.01773 |

All 16 complements triggered the original whole constant command screen.
There were 121,006 optimizer evaluations across the 16 independent fits.
The run took 42 minutes and 23 seconds on up to three local workers.
Fourteen selected fits have a positive local termination flag. The exceptions
are the fits omitting train_005 and train_007. The single-event forecasts
agree with independent replay to 3.27e-7 fitting SD and corresponding losses
to 1.79e-7. The maximum discrepancy in retained-set replay was 5.06e-6 SD.
The independent integrator uses the same vector field. Replay supports
numerical accuracy and does not establish that the model is correct.

Resume with two workers reproduced the training receipt. Repeating numerical
verification and scoring reproduced the score receipt. Results under
`output/orion-single-20261220/panel` include the following.

| File | SHA-256 of sealed payload |
|---|---|
| `decisions.json` | `db290bf5975678b0a930e344f78868603da30f2b767776fd2f32ecb8184b4c60` |
| `forecasts.json` | `67fd0d4511d3836e190eb48d1b522efbb15966417eb110107e02be89c2eb70e6` |
| `scores.json` | `240f6763fd07b3a77fb810d5f3261229543ec78430780b1c3f9448bf3fe47a5e` |

Render `coverage.pdf` and `coverage.png` with the same paths as above.
The plot shows every event and the two responses with highest average
error under the earlier 12-event fits.

```bash
.venv/bin/python -m scripts.orion_single.figure --root "$ROOT" \
  --public "$PUBLIC" --controls output/orion-identify-20261220/panel \
  --v4 output/orion-cycles-20261220/panel --grouped "$X/schedule-extrapolation" \
  --segments "$X/plateau-supplement"
```

## Separate retrospective feasibility check

After all predictions and scores were sealed, compare the stable fit for
each set of 15 directly with one alternative point from the **same**
equations. Reexpress the historical 16-event coefficients in that subset's
time, command and output coordinates using the analytic transport from the
[continuation study](PHASE_C_ORION_CONTINUATION.md). Clip once to that
subset's parameter bounds and restore its own matched-start decay. Check
activity and numerical consistency on the 15 retained events. This control
uses no optimization and produces no omitted forecasts. The alternative
is informed by all observations and cannot be used for selection. The script
is optional and requires the completed forecast and score receipts.

```bash
.venv/bin/python -m scripts.orion_single.feasibility --public "$PUBLIC" \
  --root "$ROOT" --v4 output/orion-cycles-20261220/panel
```

In the table, both waveform errors refer to the same 15 responses and
use the common denominator. Each risk uses the original fitting-subset scale
including the original perturbation and plateau penalties. The comparison is
between actual feasible points. It makes no global optimality claim.

| Deleted | Fit error | Alternative error | Fit risk | Alternative risk |
|---|---:|---:|---:|---:|
| train_002 | 0.05945 | 0.06406 | 0.06024 | 0.06502 |
| train_005 | 0.08078 | 0.05691 | 0.10948 | 0.06488 |
| train_007 | 0.07552 | 0.06270 | 0.07532 | 0.06195 |
| train_008 | 0.05566 | 0.06374 | 0.05629 | 0.06414 |

Only train_005 and train_007 show a lower error for that alternative by
more than 0.00001 in fitting-set units on all three grids. These are also
the only cases where that point has a smaller training risk and the only
two without a positive termination flag. This demonstrates a numerical
shortfall on those complements, leaving its effect on prediction unresolved.
The memory-dependent follower modulation required projection in 12 of
16 subsets, including train_007. The largest shift to the subset-specific
decay anchor was 1.28e-8 in normalized units. All projected points passed
the original checks. Independent waveform differences stayed below 3.31e-7
retained SD and cached resume reproduced the receipt in
`feasibility/report.json`.

For train_002 and train_008, neither point required box clipping. The
15-event fits have **lower** retained loss and risk than the all-event
coefficients in their respective coordinates. Thus even recovering the
all-event coefficients would not make those coefficients win this
training comparison. Including each response during fitting allows the
same equations to match it much better. This rules out a strict inability
of this graph to approximate those particular waveforms jointly at the
observed in-sample error. It does not prove that 15 training events contain
enough information to learn the required input dependence or that some
better family could not transfer more reliably. More extensive optimization
could still find other feasible solutions.
