# Can inner fits supply better starting points for the same equation?

20 December 2026 · Bounded numerical control on public training data

The earlier [event study](PHASE_C_ORION_NESTED.md) and [strict command study](PHASE_C_ORION_GROUPED.md) chose between two oscillator families. They often ended with acceptable trajectories despite incomplete optimizer convergence. Each choice had already paid for three cold fits of the chosen family on smaller training subsets. Here we give those coefficients a chance to improve the fit on the entire corresponding training complement.

## Decision fixed before scoring

Use every eligible fitting assignment in both studies and the original full-training deployment fit. Authenticate the original nested decisions from their public training complements, cold optimizer histories and inner prediction ledgers. Use exactly the selected family for each assignment. No cross-fold starts, new equations, event-specific parameters or forecast-time switching. Read the recorded outer forecasts only after freezing all new forecasts, for an exact baseline check.

Each fitting problem retains the original endpoint and gets four independent direct refinements. Slot zero starts at that endpoint. Slots one to three start at each of the chosen family's inner fits, in the original block order. Fit every slot on the complete outer fitting subset using the same fine-grid free-rollout least-squares routine, measured initial output for each event, one shared hidden preparation, original parameter box and 320 objective evaluations at most. Fix the output decay only if the original contrast test on this fitting subset supports it.

Evaluate the original risk on the fitting data. It sums normalized squared trajectory error, sensitivity to scaling the command by ±2.5% and a penalty for excessive excursions under sustained drive. A replacement must

1. reduce the original risk by at least **5%**, with strict improvement,
2. preserve or improve certified training NMSE,
3. pass all existing pathway activity and refined-grid checks.

Five percent is a preregistered engineering margin for this study. It has no statistical calibration. Keep failed attempts visible. Compare the unchanged original, the accepted incumbent polish alone, and the best eligible endpoint across the four slots. Lower risk wins, with slot order breaking ties. If no slot qualifies, return the original. This control isolates fixed-family refitting from family selection. The four-slot method has a larger evaluation allowance than the one-slot control.

## Moving a fit between coordinate systems

The same physical event can have different normalized coordinates in the two fits. Let \(T,U,Y\) be the positive time, input and output scales, \(a,b\) the input and output signs, and \(\mu_y\) the output center. Subscripts \(i,o\) denote inner and outer fits. Write

\[
r=T_o/T_i,\quad c=a_oa_i U_i/U_o,\quad d=b_ob_i Y_i/Y_o,\quad
e=b_o(\mu_{y,i}-\mu_{y,o})/Y_o,\quad h=\operatorname{sign}(d).
\]

For equal input centers the normalized input transforms by \(u_o=c u_i\). With an inverse factor \(1/|c|\) on input shape, the filtered input, command memory and innovation transform by \(c\) as well. The activated state transforms by \(h\) and the normalized output by \(y_o=d y_i+e\). The v3 recovery state has inverse-time units and transforms by \(rh\). The bounded v4 follower transforms by \(h\). The normalized output decay is multiplied by \(r\), production amplitude by \(r|d|\), and source bias changes to \(r(dB_i+\lambda_i e)\) for original bias \(B_i\) and decay \(\lambda_i\).

[The coefficient map](../scripts/orion_continuation/change.py) applies these transformations to all terms. Synthetic tests verify the full vector-field identity and measured starts under different scales and both sign conventions. The identity holds for the continuous equations before projection. Changes to input origin cannot in general be absorbed by the zero-offset saturating function, so such a start is rejected. The recorded raw transformed start can be projected onto the original box or have its decay pinned. Those are approximate optimizer starts. They receive no credit for matching an earlier fit and undergo the same checks as every other candidate.

## Reproduction

Use the same public training packet directories as the strict command study, passed as positional arguments. The event study supplies its own previously registered subset. Retain the earlier fitting directories. The numerical trial runner authenticates them and the later forecast stage requires every saved slot.

```bash
set -eu
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
B=output/automatic-construction-20261220
D=output/orion-continuation-20261220
set -- --root "$D/run" --parent "$B/schedule-extrapolation" \
    --supplement "$B/plateau-supplement" \
    --nested output/orion-nested-20261220 --grouped output/orion-grouped-20261220 \
    --v3 output/orion-stability-20261220/panel \
    --v4 output/orion-cycles-20261220/panel "$@"
python -m scripts.orion_continuation.run --workers 2 "$@"
python -m scripts.orion_continuation.panel --stage freeze "$@"
python -m scripts.orion_continuation.panel --stage score "$@"
```

Repeat the same commands to verify and resume. The `run` directory contains the decisions, frozen predictions and scores. All prior calculations and receipts remain separate. For a single numerical task, `scripts.orion_continuation.fit.fit` accepts verified rows, the chosen family, the original stable model and the three corresponding inner estimates. Public-contract checks and provenance are the responsibility of the study runner.

The prior omission results motivated this experiment. Both evaluations are retrospective on the same development system, and the two prompt variants duplicate the numerical observations. Official validation, test and private dynamics remain closed. A lower training risk cannot guarantee a lower forecast error.

## Results

**Keep the original fitting decision.** One start found a materially better training optimum. The additional search failed to improve omitted-event mean or worst-case error. The training-risk threshold protected the aggregate fitting criterion while allowing substantial growth in one of its components.

| Split | Treatment | Events | Mean NMSE | Median | Worst |
|---|---|---:|---:|---:|---:|
| Event | Original, sole polish or expanded | 16/16 | 0.41517 | 0.13897 | 2.55109 |
| Command | Original or sole polish | 16/16 | 0.64140 | 0.26409 | 2.85624 |
| Command | Expanded | 16/16 | 0.65088 | 0.22070 | 2.96130 |

All 18 assignment records were present. The two prompts have identical numerical problems, so there were nine distinct fits. The complete, unscored deployment fit stayed unchanged. No continuation from the original endpoint alone passed the replacement gate. The expanded search changed one of the eight scored fits, the cubic equation on strict command group 2.

### The one change

The original endpoint lacked a convergence flag. The candidate converged after 37 evaluations from the first inner fit. The transformed start lay inside the box. Its pinned output decay changed by less than 1e-15. The equations, output start rule and fitting inputs stayed fixed.

| Quantity | Original | Replacement |
|---|---:|---:|
| Certified fitting NMSE | 0.09191 | 0.05468 |
| Command sensitivity penalty | 0.00375 | 0.01838 |
| Sustained-amplitude penalty | 0 | 0 |
| Fitting risk | 0.09566 | 0.07305 |
| Mean omitted NMSE in this group | 1.11093 | 1.14887 |

The 40.5% gain in fitting error outweighed the 4.90-fold sensitivity penalty in the additive risk. The optimizer minimizes waveform loss. Risk is evaluated afterward. Risk fell by 23.6% even though the fitted response became more fragile under small command changes. The observation is a reason to show separate components to a reviewer. A prospective test would be required to establish a component-wise gate. No such gate was added after seeing the results.

| Omitted event | Original NMSE | Replacement NMSE | Observed difference in the curves |
|---|---:|---:|---|
| `train_004` | 0.14683 | 0.03482 | The later peak and trough align more closely. |
| `train_006` | 0.96972 | 0.42435 | A previously delayed oscillation moves earlier, now overshooting the timing. |
| `train_007` | 0.95401 | 1.17500 | The refit suppresses the oscillation despite substantial measured recovery. |
| `train_008` | 2.37317 | 2.96130 | Both forecasts produce large swings while the measured response stays low. |

The local `refit.pdf` shows all four affected curves. The other 12 command omissions were identical. The additive penalty is a stress diagnostic. These data do not show that it caused the misses or that no parameter vector could recover all responses.

### Verification and limits

- The two-worker run took 8 minutes 3 seconds, including source verification. The 36 refinements consumed 7,433 objective evaluations. Six inner starts required clipping, none had incompatible origins. There was no decay override larger than 2e-15.
- Three candidates disagreed with their fine-grid training rollout and two failed the grid-agreement check. Another 30 failed the risk margin. One passed. The algorithm retained all failures in the saved histories.
- All 64 prior nested forecast records, including both descriptions and both partitions, matched exactly. An absent or changed baseline aborts the comparison. All 192 policy-event losses agreed with a separate calculation within 8.89e-16. An independent DOP853 solver using the same vector fields agreed within 4.30e-6 fitting SD. This replay measures integration disagreement and cannot certify scientific adequacy.
- The fit protocol was fixed before the run. SHA-256 of the local protocol file is `3feaf981aa6b8d259a7e8e29a44b1864626569ab4918ac23e8e0be4f2b3de340`. The decision, forecast and score content digests are `43eab6cf9647b7d3be5c1fe432aded26642dacdc35554736eade9b423362b01d`, `535a23855b76ffec939c7c99baf76a865ffed2bf74c7ad973d28f439a0860a5f` and `a205c58a6af53b2f6c7df8028469cb5c06a3cb13a7dd09366bce04f485baed6a`.
