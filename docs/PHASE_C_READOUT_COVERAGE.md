# Coverage of the original scalar observation library

## Training-only design fixed before screening and fitting

This is a retrospective capacity check. The [earlier stationary-control comparison](PHASE_C_STATIONARY_CONTROL.md) motivated it. The fitted equations, existing choices and evaluation of the process study stay fixed. A broader search uses more computation and can overfit the same training trajectories. It supplies evidence about what the existing search omitted, without giving a forecast estimate or a global optimality certificate.

### Denominator

1. Use the authenticated public enrollment and training ledger for every packet through the process study's `enroll` and `load_fits`. Inventory all supplied-role and target-role pairs, without using packet identities, channel names, trajectory IDs or numerical errors to determine eligibility.
2. Preserve the original process readout gate from the [methods](PHASE_C_PROCESS_EVIDENCE_METHOD.md) and `proposals._extensions`. Require a bound adaptation claim for that pair, common preparation, a scalar target, a dynamic source, no strict exclusive relay and a compatible formal path. Report the looser mathematical `Link.validate` applicability separately. A direct observation with feedback could pass that test in systems whose specified pathway calls for different dynamics. Duplicate mentions do not buy additional starts. Do not issue a new model on any task.
3. For each distinct eligible pair, run the unchanged `balance.shortlist` once. Include every distinct returned (observation link, input transform, feedback) form. Keep its original transform grid winner, regression score and **both** rescaled starting vectors. No new vocabulary, grid, seed, projection screen, cut on the screen score, tuning, augmented objective or second pass. Record empty lists, counts of regression trials and the returned list in its actual order. The moment regression can itself discard forms. Exhausting its return list cannot test a discarded start or absent equation.

### Matched computation

* Before the screen, bind the method, public and training receipts, control detection and eligible roles. Before fitting, seal the full returned designs and check the exact original nominee starts against the process ledger. Cache individual attempts by plan, assignment, design, start and arm. A completed comparison can be rechecked from saved endpoints without running the screen or optimizer again. Up to three local workers with one numerical thread each.
* For each start fit ordinary trajectory error with a free rate using `process_evidence.optimize.attempt`. Whenever the original clean stationary rule applies, repeat from that same seed with its projected rate using `stationary_control.fitting.attempt`. Keep the original 108-call limit per attempted vector, counting unstable trials, and at most two distinct native endpoints for replay. Refit the nominees as part of the same pass. Check equality of the start, coefficients, diagnostic records and original eligibility outcomes, including failures, against the prior ordinary fits in both arms. Parity is a check on implementation, never a criterion to tune or discard starts.
* Retain original finite, domain, two-grid, activity and formal-path checks. Re-evaluate ordinary training NMSE from unscaled levels after time zero with pooled training variance and equal event weights. Report equilibrium displacement, absolute return and control-subtracted return with the existing matched design and direction checks. Keep original process and strict grades separate from numerical qualification. Missing support, an invalid start or a failed audit earns no credit. Report failed fits and actual work in each arm.
* Within a role and rate treatment, the descriptive result for a form is its best numerically qualified start by unrounded training NMSE, breaking ties by start index. Rank such forms by that error, then original invitation order. Report both the actual link-diversified invitation position and raw moment-error position (ties as in the original screen before diversification), counted from one over the entire return list including failed fits. Also report the rank within observation link. Compare the minimum qualified NMSE in the original nominees with that of the complete return list under the same rate rule. Show any tradeoff with recovery or the stationary gap. If either set is empty, leave the comparison unresolved. Report paired changes only where both versions qualified, with differences up to \(10^{-12}\) considered ties for counts.
* The same matched interventions can appear in many fits. They do not provide independent replications. Broader training success can expose a shortlist limitation. Failure to improve leaves optimization, the initial screen, data and equation limitations entangled.

### Command sequence

From the project root, with the authenticated public and training archives present, run

```sh
export PYTHONPATH="$PWD/src:$PWD"
.venv/bin/python -m scripts.readout_coverage plan
.venv/bin/python -m scripts.readout_coverage screen
.venv/bin/python -m scripts.readout_coverage fit --workers 3
.venv/bin/python -m scripts.readout_coverage verify --workers 3
```

The separate, ignored directory is `output/orion-readout-coverage-20261226/`. Repeating a phase checks and reuses its completed receipts. The last phase reconstructs the comparison, including native replay and reference parity. It cannot perform new optimization.

<!-- end of fixed design -->

## Results

**The final three places missed a slightly better form. Expanding the list left most of the error and the stationarity tradeoff intact.** This evidence comes from one eligible training system. It does not establish an irreducible error floor.

All nine 16-event training packets entered the scan. Eight scalar packets admitted a basic mathematical link. Seven of those lacked a bound adaptation claim, including one with an exclusive relay. The two-output packet could not use this scalar law. Only `ff093eb7354ac126/full`, role pair `u1-y1`, passed the unchanged invitation rule. Its 1,600 moment regressions produced 72 distinct forms spanning three observation links, six input transforms and four feedback choices. All had an eligible clean equilibrium. Two starts and two rate rules per form gave 288 fits. All 12 reruns of the earlier ordinary nominees matched their original numerical records exactly, including failed fits.

| Rate rule | Best of three | Best of 72 | Relative reduction | Qualified starts | Forms with a qualified start | Calls used / cap |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Free | 0.04793036 | 0.04726587 | 1.39% | 81/144 | 51/72 | 4,465/15,552 |
| Equilibrium enforced | 0.06244195 | 0.06193606 | 0.81% | 85/144 | 55/72 | 4,679/15,552 |

All errors are training NMSE. The expanded comparison spent 24 times as many slots, including the original three forms. The original free and constrained nominees used 194 and 184 calls respectively. The expanded runs additionally incurred 764 and 776 within-fit audit integrations, excluding the later replay. Thirty forms qualified from both starts under each rule. There were 39 and 38 grid discrepancies, and 24 and 21 starts without a feasible trajectory, in free and constrained fits respectively. Thirteen free and fourteen constrained runs reached the call cap. Failure from two starts is inconclusive about a form's attainable error.

### Screening, starts and effective terms

| Observation, input, feedback | Raw rank | Invitation | Free fit rank / NMSE | Constrained rank / NMSE |
| --- | ---: | ---: | ---: | ---: |
| Log odds, odd log, linear (nominee) | 1 | 1 | 5 / 0.047930 | 5 / 0.062442 |
| Log, log ratio, linear (nominee) | 25 | 2 | 19 / 0.297187 | 19 / 0.313407 |
| Linear, tanh, linear (nominee) | 49 | 3 | 43 / 0.488867 | 46 / 0.546132 |
| Log odds, log ratio, linear | 3 | 5 | 1 / 0.047266 | 1 / 0.061936 |
| Log odds, log ratio, mixed | 4 | 6 | 2 / 0.047266 | 2 / 0.061936 |

The screen itself retained the best observed form and ranked it third, including within log odds. Reserving one place per link moved it to fifth. All 48 log-odds fits per rate rule passed numerical checks. That qualification difference matters when interpreting the poor performance of other links.

In the best form, the fitted drive uses the existing odd extension of the log ratio
\[
g(u)=\operatorname{sgn}(u)\left[\log(1+|u|/w)-\log(1+|u|/(w+h))\right].
\]
It saturates in magnitude as the drive grows. The earlier best nominee used only the first log. Start 1 (zero-based) gave the lower error in each rate arm, but the two starts differed by less than \(7\times10^{-12}\) in NMSE. In both arms the second-ranked form effectively recovered the first, with a cubic coefficient below \(2\times10^{-37}\) and less than \(2\times10^{-13}\) difference in NMSE. Their fitted log-odds margins reached the lower bound to numerical precision. Agreement of these starts need not imply parameter identifiability or reliable extrapolation.

### Recovery and limits

The best earlier and expanded fits all reproduced **12 of 12** absolute returns and **12 of 12** matched returns. These comparisons share one control. The best free fit displaced its stationary level by +0.0181405 in raw units (+0.12673 training SD), slightly more than the earlier +0.12593 SD. The best constrained fit had zero drift at stored precision and 31.04% higher training NMSE than the best free fit.

Of 78 starts qualified in both arms, the constraint raised NMSE in 75 and lowered it in three. Of the 51 forms with a qualified start in both arms, it raised the best error in 49 and lowered it in two. Across the individual qualified fits, 71 of 81 free and 85 of 85 constrained passed the matched recovery assessment. The broader process and strict assessments remained unresolved for the best forms. Neither this fit quality nor the structural return implies that an upstream relay and the intended accumulation have been established.

The data point to a small opportunity cost from the final shortlist. They leave the much larger transient and equilibrium tradeoff unresolved. Further causes could include the shared readout dynamics, observation assumptions, inherited initialization, finite integration resolution or local optima. This comparison cannot separate those explanations or measure generalization.

### Receipt and join guide

The local receipts require the original sealed training inputs and prior stationary-control receipts. The three JSON artifact digests are

* `plan.json` — `f5cf25dd8e22facf4675810afab73cacf902b579c7562f98c8617801c47ea0e6`
* `screen.json` — `10480ab8ff964b2156b939b2b5410f9279e53dbc39183cc247550087618b9534`
* `summary.json` — `c72525d82d0c255ab5de5460feec4d21169e9b0058c9406e5ad65801029dfcc7`

Use `summary["tasks"][packet]["roles"][pair]["forms"][key]` with `key = ids.content_hash(readout)`, where `readout` is the full dataclass dictionary of the link including role aliases and maximum. The best key is `a73a0f374fb70b4cc64e5d7d79355e05e89e3941fec6be19fc3e46f098ca9540`. The ordered vectors in `seeds[j]` are the original two starts. The `free` and `fixed` subrecords each provide `starts[j]`, `best_start` and the form-level rank. Each start binds its fit and audit files under `slots/<packet>/<key>/<arm>-<j>{,-audit}.json`. The constrained receipt includes the projected vector. Verification with two workers reproduced the three-worker summary digest from the saved fits.
