# Ranking completed fits by the shape of their turning points

This development comparison keeps the [same compact fits](PHASE_C_CLOSED_RESPONSE.md).
A useful failure of [coefficient backtracking](PHASE_C_PROTECTED_STEP.md)
is a shallow extra peak that toggles a binary check. Compare graphs before
spending another optimization step. The following rule is set in advance of
the new comparison. The earlier development results motivated it.

## A distance that integrates over prominence cutoffs

For each pulse in the fitting data start at its automatically detected onset.
Scale the remaining time to $[0,1]$ and divide each target by its pooled
fitting SD. Treat interior local maxima and minima separately. Count peaks
at or before $t$ with prominence at least $p$, and call the number $N^-(t,p)$.
Count those still to come in $N^+(t,p)$. For a forecast $f$ and observation
$y$ compare

$$
D(f,y) = \sum_{s\in\{-,+\}}\int_0^1\int_0^\infty
  |N^s_f(t,p)-N^s_y(t,p)|\,dp\,dt .
$$

Add the distance for minima. This is the exact area over a finite collection
of rectangles. A single unmatched peak of prominence $a$ costs $a$.
Replacing a single peak at $t$ with one of prominence $b$ at $u$ costs
$|a-b|+2\min(a,b)|t-u|$. Indeed, above the smaller prominence only one
event has a peak and below it both counts disagree between $t$ and $u$.
Symmetry and the triangle inequality follow from the absolute difference.
This is a pseudometric on curves. Curves can have identical turns but
different offsets, slopes or levels. Near ties can change how prominence
is assigned, so this gives no stability bound on perturbations of the raw
signal. Many small noise peaks can still matter. We test the noise-free case.

## Locked development comparison

1. Reuse the original fitting subset, domain and graph checks and original
   one-standard-error shortlist. No coefficient updates. Compare the same
   candidates at every eligible task. Unknown or absent secondary effects
   contribute no fictitious evidence.
2. Exclude changes that lose an already successful pulse timing/count check
   or any successful paired response check. Integrate over **all** cutoffs
   when ranking the survivors. The original binary checks remain protections.
3. Compare mean fitting NMSE, mean distance across active events and targets,
   and the mean squared relative waveform error of informative matched pairs
   for each other driver. The primary choice must weakly improve every
   block relative to the original and strictly improve at least one. Rank
   these candidates by the largest ratio to the original across nonzero
   blocks, then sum of ratios, graph complexity, and stable identifier.
   Always include the original. Preserve the nondominated set for review.
4. Compare to the same protected pool ranked just by level or just by shape.
   Keep every ODE and simulation unchanged. Seal every choice first, issue
   and verify the curves independently, then evaluate every omitted public
   training event and full-data replay separately. Do not tune any tolerance
   using these scores. Scientific interpretation remains unresolved.

## Observations on the development panel

Run after fitting the compact candidates.

```bash
.venv/bin/python -m scripts.turn_distance.study --root "$NEW_ROOT" \
    --source "$COMPACT_ROOT" --workers 2 "$PUBLIC"/*/
```

Of 140 decisions, 20 had compact graphs to compare. Counts include the
named and anonymized versions of both numerical systems. Each row in the
table evaluates the same 16 omitted schedules. The last two columns count
how often insulin passed the count and timing checks on the 11 meal events.
Every glucose count and timing check passed.

| Secondary ranking | Canonical NMSE | Perturbed NMSE | Canonical peaks | Perturbed peaks |
|---|---:|---:|---:|---:|
| Original simplicity preference | 0.005755 | 0.009917 | 10 | 8 |
| Lower level error | 0.005901 | 0.010056 | 10 | 8 |
| Lower integrated discrepancy | 0.005435 | 0.009562 | 10 | 7 |
| Dominance on all blocks | 0.005755 | 0.009918 | 10 | 8 |

When fitting all 16 canonical training events, the dominance rule kept
five distinct sets of coefficients for review. It chose a ten-state
graph over the eight-state original. Fitting NMSE fell from 0.003655
to 0.003258. All 112 previously successful response comparisons still
passed. The infusion-induced insulin difference at the largest observed
contrast was +16.64 pmol/L compared to +15.99 observed and +17.36 in
the earlier fit. In this event the observed glucose maximum occurred at
minute 68 and the predicted one at 69. The observed insulin peaks at
minutes 41 and 101 became 44 and 100, within about 5.2 and 1.6 pmol/L.

This improvement in the full fit did not reduce the average error of the
dominance rule on omitted events. Shape alone improved the mean but lost
another timing check on perturbed data. Keep the simpler graph and the
mechanistically distinct alternatives in the report. The largest independent
integration discrepancy was below 0.0000066 fitting standard deviations.
The decision, prediction and score digests were reproduced using three
workers after the original run with two.
