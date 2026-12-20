# Do errors early in a response identify a poor graph fit?

Development ablation. An output loop can predict a long trajectory reasonably
well while exaggerating the initial response to a changed input. We found
such an error when reviewing the signed feedback fits. The following comparison
uses the already estimated four-state delayed inhibition graphs.

## A generic loss for a repeated intervention

Compare two records with the same time grid, starts, auxiliary histories,
other external inputs, fixed covariates and hidden preparation. Find the
first interval on which the remaining command differs. Measure the effect
from its right endpoint onward. Use all such pairs, without a manual list.
A nonzero output difference before the change is evidence against the common
preparation or observational assumptions. Exclude such pairs from this loss
and record them. This experiment assumes exact training records up to a
numerical floor. With noisy or unsynchronized measurements a noise and
alignment model would be necessary.

Take prefixes through 1, 2, 4, ... intervals and the whole remaining record.
For irregular time points use the first sample at or after each doubling of
the elapsed time and remove repeated endpoints. For each output in each
pair, let $d$ and $\hat d$ be its observed and simulated contrasts after the
input change. For endpoint $h$ let $V_h=\sum_{i=1}^h d_i^2$. Include only
prefixes with RMS above $\sqrt{\epsilon}$ in training standard deviation
units, with $\epsilon$ floating-point precision. For $H$ informative prefixes
the loss is

$$
R = \frac{1}{H}\sum_h \frac{\sum_{i=1}^h (\hat d_i-d_i)^2}{V_h}
  = \sum_i (\hat d_i-d_i)^2
       \left(\frac1H\sum_{h\ge i}\frac1{V_h}\right).
$$

The second equality follows by switching finite sums. Reverse cumulative
sums give a row weight for each sample, so one sparse matrix applies the
loss to the residual and to every column of its sensitivity matrix. With
$P$ pairs and $n$ observations this needs $O(Pn)$ space and work per column
on a regular grid. A candidate that predicts no difference pays exactly one
unit per informative comparison. Normalization makes the loss invariant to
offsets and nonzero changes of measurement units. This checks early response
gain without having to estimate a numerical derivative.

## Evaluation fixed before the new refits

* Reuse each signed loop from fitting on the public event complement or
  from all public training events. Keep stable activation and delayed
  inhibition, a shared start, and the input and measurement scales. Retain
  any decay exactly identified by contrasts of measured starts. Never
  change this model when there are no informative matched interventions.
* Give each refit at most 100 evaluations on the parent fitting grid and
  40 on a grid twice as fine. Fit by level error only, levels plus whole
  contrast error, and levels plus the prefix loss. Each scalar block is
  the equal-weight mean of its comparisons. For each new block match
  its coefficient to the ratio of parent level loss to parent block loss.
  Hold it fixed during fitting. This equalizes initial contributions.
* Report all three unconstrained endpoints after checking the autonomous
  rollout and active pathways. Also keep a guarded version of each. Reject
  if any previously aligned complete pair becomes non-aligned (nonpositive
  inner product with observed contrast), or if either training level error
  or the parent's command perturbation risk rises by more than one standard
  error of the original event losses. For paired objectives require lower
  training response loss. Compare retained endpoints by the corresponding
  fixed training objective, including the original as an alternative.
* The primary new comparison is the guarded prefix fit against the original.
  No recalibration using the scores. Preserve all fitting failures. Lock
  fitting decisions before forecasting. Independently verify predictions,
  seal them before scoring, and evaluate every omitted event. Scores on
  the familiar development set do not establish generalization.

## Results on the two signed feedback presentations

Both presentations gave the same numerical results. Each has 16 omitted
events. The first replay screened fitting endpoints using the comparison
of the two-substep fitting solver with the adaptive check. This rejected
six of 30 endpoints per presentation. We replayed all the same coefficient
vectors with successive grid doubling (including all stress checks) and
recovered all six. The second pass did no coefficient optimization. Both
passes left the primary result unchanged.

| Objective with protections | Mean NMSE | Median NMSE | Worst | Won / lost / tied against parent |
|---|---:|---:|---:|---:|
| Original inhibited loop | 0.39611 | 0.12575 | 2.55109 | 0 / 0 / 16 |
| More level fitting | 0.39961 | 0.11700 | 2.54934 | 9 / 3 / 4 |
| Also match full responses, refined verification | 0.48404 | 0.11546 | 2.76682 | 2 / 2 / 12 |
| Also match nested response windows | 0.44307 | 0.11035 | 2.31457 | 3 / 1 / 12 |

There is a real tradeoff. In one fitting subset the nested loss fell from
14.79 to 0.714 and level loss fell from 0.0405 to 0.0349. In the omitted
group the negative pulse improved from 2.55 to 2.31, the sustained negative
step from 0.0839 to 0.0825, and the repeated intervention from 0.301 to 0.113.
But the fastest periodic command deteriorated from 0.905 to 2.083. That one
loss dominates the three wins. Without the extra protections the refined
prefix result also has a worse mean (0.44166) even though ten events improve.
The original delayed-inhibition model remains the preferred standalone
option among these comparisons. This control diagnoses transfer at different
timescales. It does not justify promoting the extra objective.

The procedure for the original and refined verification passes is

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.response_windows.study --root "$WINDOWS" \
    --source "$CYCLES" --workers 2 "$P1" "$P2"
.venv/bin/python -m scripts.response_window_replay --root "$FINE" \
    --source "$WINDOWS" --workers 2 "$P1" "$P2"
```

Use the two public packets from the
[delayed-inhibition comparison](PHASE_C_ORION_CYCLES.md) in the same order.
Repeating each pass with one worker in place of two reproduced the score
digests. The largest discrepancy from independent adaptive integration on
the issued curves was below 0.0000044 fitting standard deviations.
