# Does a change in command alter the speed of a feedback loop?

20 December 2026 · Development protocol fixed before this comparison

## Evidence and scope

In the unpartitioned public training data, three pairwise contrasts from one shared zero-command history have distinct initial outputs. A single positive decay explains all three normalized output differences with maximum absolute discrepancy 1.36e-8 or less. They are dependent contrasts. This gives little support for adding a direct output-to-loop edge at rest and does not rule out coupling under drive. In every fit the established matched-start test is repeated using only its fitting subset. A supported decay is pinned only for that fit. The separate synthetic control motivated checking this issue.

A second observation suggests a timing mechanism. Under the same measured start, pulses of both signs can advance subsequent maxima relative to the undriven response. The shifts vary with pulse size. This motivates a single bounded adjustment to the speed of the two interacting hidden states during input changes. It does not identify that mechanism. The prior event, grouped-command and synthetic studies and the unpartitioned training records informed the hypothesis. Any predictive comparison here reuses development data.

## One proposed edit

Use one signed input, one signed measured output, common hidden preparation, continuous linear input interpolation and the public feedback role and oscillation eligibility checks. Preserve the previously selected loop, normalization and parameter bounds for each fitting subset. Take the original vector field for command memory m, activation x, opponent v and measured output y. With normalized command u and original positive input shape s, define

    r = (tanh(s*u) - s*m) / tanh(s)
    C = exp(g * r^2 / (1+r^2)),   -2 <= g <= 2.

Multiply the entire x and v derivatives by C. Leave m and y equations unchanged. At g=0 the original graph is exactly nested. The sign of g controls acceleration or slowing. The multiplier is invariant to joint reversal of command and memory and lies between exp(-2) and exp(2). At constant drive it tends to one. It preserves the planar nullclines, the steady-command limiting dynamics and the measured-start decay law. The bounded loop retains its inward-pointing boundaries. The cubic loop retains its dissipative highest-order feedback with positive bounded speed. These facts do not guarantee accurate phase or a unique limit cycle.

## Matched fitting and decision

1. Use the prior nested family's unmodified training endpoint on each of the four event and four grouped-command fitting subsets, plus the full-data fit. Complete the same comparison separately on the synthetic probe using its earlier interval-policy oscillator. Only the current subset supplies numerical inputs. Require a verified public contract and a whole event or interval with sustained oscillation. Never use names, event identities or request designs to configure a fit.
2. Refit the original and expanded graphs from exactly that common endpoint with all permitted original coefficients free. The edit starts at zero. Each arm receives one full-waveform box-constrained trust-region least-squares solve with a ceiling of 320 objective evaluations. Use the same resolved integration grid and derivative implementation for both arms. Weight events equally, normalize by fitting output SD and exclude initial observations. Keep the lowest finite objective iterate. An endpoint must pass activity and mesh checks. Report both raw trials even if rejected. No second start or unbudgeted retry.
3. On each fitted subset, project the extra speed sensitivity off all free parent sensitivity columns, including shared initial states, at the nested point and the expanded optimum. Use normalized Jacobian columns and a relative SVD threshold of 1e-8. Require at least 1% of the original column norm and at least 0.001 fitting SD per unit gain remaining at both points. Require a change of at least 0.01 SD RMS when the fitted gain alone is set back to zero. Record bound contacts. These checks measure local separation and numerical activity. They do not establish structural or statistical identification.
4. Retain the original unless the unchanged refit is qualified and improves training risk without worsening certified training error. Risk is free training NMSE plus the original command perturbation and sustained excursion penalties. Use this better eligible unchanged endpoint as the comparator. Adopt the revised graph only if it passes step 3, lowers both comparator risk and certified NMSE by at least 5%, and protects each fitting event with comparator NMSE at most 0.10 by keeping error at most 1.25 times its value plus 0.01. A prediction failure is recorded, never replaced after seeing a response. Always abstain from a scientific finding.
5. Seal all decisions and then all forecasts before scoring. Report original, unchanged refit, expanded refit, protected unchanged and automatic policies. Mean requires complete coverage. Give median and worst of finite event NMSEs. Use the corresponding outer training variance, excluding the predicted initial sample from error. Include timing descriptively via mean absolute error in the times of the global maximum and minimum divided by twice the duration (sum of the two time errors divided by twice duration, earliest ties, post-start samples). Report each split separately. The synthetic comparison uses the previous four schedules and the same scoring convention and is retrospective. No official validation, test, private data or tuning of this rule after scoring.

## Results

**Keep the transient multiplier experimental.** The decision admitted it once across the eight omissions. It improved one pulse and damaged all three undriven forecasts in the same group. Under conventional event omissions the tiny improvement came entirely from refitting the old graph. The scientific status remains unresolved throughout.

Timing is the average absolute displacement of the global maximum and minimum expressed as a fraction of the duration. Repeated peaks can switch which maximum is largest. This is a descriptive measure of landmarks, with no interpretation as a unique phase. Medians, worst errors and timing below use issued forecasts only. Missing means indicate incomplete coverage.

| Design | Policy | Coverage | Mean NMSE | Median | Worst | Timing |
|---|---|---:|---:|---:|---:|---:|
| Event | Original | 16/16 | 0.41517 | 0.13897 | 2.55109 | 0.21224 |
| Event | Raw refit | 12/16 | — | 0.09839 | 2.54971 | 0.18333 |
| Event | Raw edit | 8/16 | — | 0.08486 | 0.59754 | 0.16979 |
| Event | Protected unchanged | 16/16 | 0.41469 | 0.13897 | 2.54971 | 0.21214 |
| Event | Automatic | 16/16 | 0.41469 | 0.13897 | 2.54971 | 0.21214 |
| Command | Original | 16/16 | 0.64140 | 0.26409 | 2.85624 | 0.17839 |
| Command | Raw refit | 12/16 | — | 0.05826 | 2.85036 | 0.15306 |
| Command | Raw edit | 12/16 | — | 0.09122 | 2.91879 | 0.15819 |
| Command | Protected unchanged | 16/16 | 0.64305 | 0.26409 | 2.85036 | 0.17844 |
| Command | Automatic | 16/16 | 0.64857 | 0.26409 | 2.85036 | 0.18057 |
| Synthetic | Original | 4/4 | 0.99190 | 0.70016 | 2.25957 | 0.28688 |
| Synthetic | Raw refit | 4/4 | 0.99189 | 0.70014 | 2.25958 | 0.28688 |
| Synthetic | Raw edit | 4/4 | 0.93873 | 0.71693 | 2.14489 | 0.28688 |
| Synthetic | Protected unchanged | 4/4 | 0.99190 | 0.70016 | 2.25957 | 0.28688 |
| Synthetic | Automatic | 4/4 | 0.99190 | 0.70016 | 2.25957 | 0.28688 |

### Decisions and failures

Each row uses one separately trained policy. The event and command designs reuse the same 16 training events. The synthetic probe is a separate four-command exercise on already studied responses.

| Omission | Loop | Original | Refit | Edit | Automatic | Decision and training-only reason |
|---|---|---:|---:|---:|---:|---|
| Event 0 | v4 | 0.28895 | — | — | 0.28895 | Original. Both fits disagreed with the refined rollout. |
| Event 1 | v4 | 0.96043 | 0.95851 | — | 0.95851 | Refit. The edit disagreed with the refined rollout. |
| Event 2 | v4 | 0.22692 | 0.20054 | 0.20146 | 0.22692 | Original. Risk rose under both changes. |
| Event 3 | v3 | 0.18438 | 0.11714 | 0.19618 | 0.18438 | Original. The edit harmed a protected event. |
| Command 0 | v4 | 0.05160 | 0.05164 | 0.07369 | 0.07369 | Edit. All checks passed. |
| Command 1 | v4 | 1.14222 | 1.14883 | 1.11389 | 1.14883 | Refit. The edit missed the improvement margins. |
| Command 2 | v3 | 1.11093 | — | — | 1.11093 | Original. Both refits failed mesh agreement. |
| Command 3 | v4 | 0.26084 | 0.26121 | 0.23627 | 0.26084 | Original. Weak initial separation and a harmed protected event. |
| Synthetic | v3 | 0.99190 | 0.99189 | 0.93873 | 0.99190 | Original. Insufficient risk reduction. |

The full deployment fit selected the original v4 graph with a numerical polish. Its training NMSE was 0.06204. The edited fit reached 0.06050 with two protected-event violations and insufficient improvement in both scores. It received no omitted-event score.

### Why the one accepted change failed

[All four trajectories in the affected group](../output/orion-reentry-20261220/comparison.pdf) show that the pulse improved from 0.06005 to 0.03601 while the undriven mean worsened from 0.04879 to 0.08624. Here the three flat histories were all absent from fitting. In the absence of drive the command filter remains zero, so the multiplier is precisely one for **every** gain. The difference at rest must come from changes to the other fitted coefficients.

For a descriptive check, decompose the mean squared residual at each time into the squared mean across the three initial readings and the variance about this mean. After averaging over time and normalizing by fitting variance, the common part grew from 0.048629 to 0.086037 and the variance from 0.000160 to 0.000208. Thus **99.87% of the extra loss at rest was shared**. The different measured starts explain very little of that increase. This diagnosis uses already scored events and did not enter the acceptance rule.

The new direction was locally distinguishable on this training subset. At the original point 11.9% of its weighted tangent remained outside the span of the original coefficient and shared-start sensitivities. At the edited point 9.5% remained. Removing the gain at fixed coefficients moved the training forecasts by 0.573 SD RMS. This establishes local activity. Neither it nor the 10.4% training-error reduction protected the omitted common motion. These results motivate checking which coefficients can be adjusted without changing a reference trajectory.

## Verification and use

The pilot used 1,492 additional objective evaluations on the unchanged graph and 1,646 on the edited graph across all ten comparisons. Seven of the 20 optimizer calls did not report convergence. Five endpoints failed mesh checks. All failed arms remain in the ledger. The run took about 137 seconds with three single-threaded CPU workers, excluding the original fits, prediction and independent verification. A single-worker resume returned identical decisions. The post-lock score repeated exactly. The largest original forecast discrepancy was below 5e-15 fitting SD. Independent DOP853 integration agreed within 4.33e-6 SD. Separate arithmetic checked 160 issued arm-event scores to 8.89e-16, reproduced timing exactly and accounted for all 20 missing arm-event scores.

The Python interface returns the paired decision including frozen analytic models, constraints, optimizer results and scientific abstention. Use a disjoint writable directory. The standalone default computes both original fits and chooses by the previously defined risk. To reproduce the panel, supply its verified preselected endpoint as the optional pair of family and original outer fit directory. The nested estimator uses no inner forecast as an optimizer start.

```python
from pathlib import Path
from scripts.graph_release.release import packet
from scripts.orion_reentry import fit, verify, predict, selected

text, rows = packet(Path(public))
decision = fit(text, rows, checkpoint=Path(root))
assert decision == verify(text, rows, checkpoint=Path(root))
if "abstain" not in decision:
    graph = selected(decision)
    response = predict(graph, request)
```

The matching CLI is `python -m scripts.orion_reentry --root NEW PUBLIC`. Repeat with `--verify --requests REQUESTS.json --out NEW_FILE.json` to issue from the saved decision. Both invocations accept the same optional `--prior v4 ORIGINAL_DIRECTORY` or v3 equivalent. This interface covers a single eligible signed feedback contract and the specified analytic families. It does not certify the mechanism.

Use the previous [nested](PHASE_C_ORION_NESTED.md), [grouped](PHASE_C_ORION_GROUPED.md) and [synthetic](PHASE_C_ORION_PROBE.md) journals for the original study. Set PUBLIC to the public hard signed-feedback folder. These commands prepare, lock and score the comparison.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
X=output/automatic-construction-20261220
set -- --root output/orion-reentry-20261220/run --public "$PUBLIC" \
  --nested output/orion-nested-20261220 --grouped output/orion-grouped-20261220 \
  --v3 output/orion-stability-20261220/panel --v4 output/orion-cycles-20261220/panel \
  --parent "$X/schedule-extrapolation" --supplement "$X/plateau-supplement" \
  --synthetic output/orion-probe-20261220/locked/public \
  --interval "$X/probe-fixed/add/interval-review"
python -m scripts.orion_reentry.train --workers 3 "$@"
python -m scripts.orion_reentry.panel --stage freeze "$@"
python -m scripts.orion_reentry.panel --stage score "$@"
```

The original text is archived in `output/orion-reentry-20261220/protocol.md`. The SHA-256 identifiers bind the pre-score protocol and corresponding sealed records.

| Item | Identifier |
|---|---|
| Protocol | `660a8ef043e4e5bfc7d20df9b1af9bd70836690d8a960e0ae87de0a78928c2c2` |
| Decisions | `65e5e7fa6bc13b0332240c198a1a11a1ee4dc0345ceca7984b64118907709a89` |
| Forecasts | `e59123d14041541b0e3d02d4701cb5d64a20af3b54e707902cc6b378713b2cb8` |
| Scores | `8cb523459d9753c53e0d7595293d989448d9eab3260a0c5a8686b6a5a10034d3` |
