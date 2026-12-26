# Can a stationary training control fix the equilibrium of a fitted readout?

## Design recorded before fitting

This exploratory diagnostic uses the existing process study's public training roster and its original scalar algebraic readout starts. It changes no primary decision, scientific review, model or forecast. It does not estimate transfer performance. An earlier inspection motivated the question, so this is a retrospective, paired training comparison.

### Scope and premise

Use the authenticated training enrollment and fit manifest for **every** packet. In each event with at least two increasing sample times, check exact equality to the first sample of every supplied input and auxiliary series, and separately of every measured target. Fixed covariates are constant by definition. Work in the recorded units before rescaling. The assumption of clean exact observations is explicit. Rounding, quantization, measurement error or unrecorded forcing would invalidate this rule.

Retain every original `Link` option in the ledger, even if its free fit failed. Enforce an equality only for a valid single-output link under common preparation, at a common level found on one or more flat responses under constant inputs. Abstain for no evidence, contradictory levels, a nonstationary response starting at that same level under constant inputs, or an inadmissible level. Report tasks without such a readout and retain failures. Never translate an equilibrium into a restriction on a multistate graph.

### Why the restriction is exact within this family

In the original normalized coordinates let

\[
  L(y) = L(y_0)+z+c[g(u)-g(u_0)],\quad z(0)=0,\qquad
  \dot z = a-b f(y)-d y^3 .
\]

The admissible linear, log and log-odds links are strictly increasing on their domains. For constant drive the scalar evolution is autonomous and locally unique. A nonstationary solution cannot revisit the same value. Thus a clean flat response at \(y_*\) implies

\[
  a=b f(y_*)+d y_*^3 .
\]

The feedback is linear, quadratic on the nonnegative domain, cubic, or linear plus cubic. The return coefficient \(b\) is strictly positive and \(d\) is nonnegative, zero unless the feedback is mixed. The root is unique on the admissible domain. A constant observation alone cannot establish that unmeasured physical states have stopped moving.

### Matched fitting and checks

* Use the sealed free-rate fits as the comparator, with their original training calls and audits. Recheck qualified native endpoints. For each eligible readout, initialization and objective, fit once from the same initial vector with the rate eliminated. Keep the original ordinary loss and, where assigned, the original landmark-augmented loss. Never warm start at the free result.
* Preserve the native box. With normalized \(|y_*|\le1\), the rate bound is automatic for a single feedback term. In a mixed model, rescale the third coefficient within the remaining feasible interval conditional on \(b\) only where necessary. Keep its original starting value when feasible, otherwise use the nearest feasible value. Include the total derivative of the transformation. Reject invalid domains or unsupported scales. Retain bounded least squares, measured starts, penalties, sensitivity integration, the original instability backoff on the surviving return and response gains, and the original total cap of 108 calls, including invalid trials.
* Audit at most two distinct feasible candidates per fit in native coordinates. Retain the original finite, domain, activity, formal-path and two-grid checks and the original objective for choosing within a slot. Do not substitute constant curves for numerical replay. Recompute all eligible endpoint scores and process findings, keeping scientific interpretation separate from numerical eligibility.
* A replay-qualified pair contributes the constrained minus free training NMSE, equally weighted across events after the initial sample, normalized by the pooled training variance. Compare every slot and summarize by objective, including the best qualified NMSE in each arm as a descriptive statistic. Count absolute deltas at most \(10^{-12}\) as ties. Tabulate missing comparisons and work. An objective improvement under the restriction can also reflect a different optimization path.
* For each endpoint report the equilibrium minus observed level in raw and training SD units, the normalized rate at the observed level, the largest drift on flat controls, and the original interior-equilibrium flag. Solve only on the admissible domain. Report absent finite roots explicitly. Use the existing `controlled_recovery.assess` without changing its direction, return, matching or unresolved rules. Report absolute return and control-subtracted return on the same jointly supported pairs, plus the joint assessment and observed coverage. Multiple starts, objectives and shared controls are repeated measurements, not independent evidence.

### Execution

The local CLI uses the study's training API, freezes its inputs, this plan and the implementation before fitting, and writes immutable per-slot and summary receipts. Repeating the command checks and reuses completed slots. The verification mode recomputes the numerical and scientific checks from saved native endpoints without fitting. All outputs stay in the separate diagnostic directory.

```sh
export PYTHONPATH="$PWD/src:$PWD"
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1
.venv/bin/python -m scripts.stationary_control plan
.venv/bin/python -m scripts.stationary_control fit
.venv/bin/python -m scripts.stationary_control verify
```

<!-- end of fixed design -->

## Results on the sealed training comparison

**Exact stationarity removes a real failure that a qualitative return check can miss.** It increased training NMSE for every numerically qualified pair in this study. The constraint is useful evidence about a proposed equation's baseline. It does not by itself improve its transient dynamics.

All nine training packets contributed 16 events each. Seven had a single target with a common stationary control level. One had no stationary target under fixed input. The remaining two-output packet showed departures from a stationary level under other constant-input runs. Only one packet, `ff093eb7354ac126/full`, had any proposed scalar readouts. Its three forms each had two starts and two objectives. The other eight contributed no refits. This is a within-system comparison.

The only fully constant control for this packet was row 4 (zero-based). Its target stayed at 0.326813016, also the exact start of every event. All 12 informative sustained steps were matched to that one control. In each arm seven of 12 fits qualified. Three log-link slots failed the original integration-grid check and two linear-link slots never produced a feasible trajectory. The failures were paired, with no substitution or relaxation.

| Objective | Matched fits | Best free NMSE | Best constrained NMSE | Relative change | Median paired change | Free / constrained calls |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| Ordinary | 4/6 | 0.047930 | 0.062442 | +30.28% | +0.015366 | 194 / 184 |
| With landmarks | 3/6 | 0.049686 | 0.064074 | +28.96% | +0.014390 | 185 / 160 |

Each side had 1,296 allowed sensitivity calls. The free side reused 379 recorded calls and the constrained side used 344 new calls. Each had 60 within-fit audit integrations under the original accounting. These counts exclude the subsequent replay checks. The lower realized count does not establish a speedup.

| Link and input transform | Objective | Start | Free NMSE | Constrained NMSE | Free equilibrium gap in SD | Free absolute / matched returns |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| Log-odds, odd log | Ordinary | 0 | 0.047930 | 0.062442 | +0.125932 | 12 / 12 |
| Log-odds, odd log | Ordinary | 1 | 0.047930 | 0.062442 | +0.125933 | 12 / 12 |
| Log-odds, odd log | With landmarks | 0 | 0.049686 | 0.064074 | +0.105656 | 12 / 12 |
| Log-odds, odd log | With landmarks | 1 | 0.049686 | 0.064075 | +0.105656 | 12 / 12 |
| Log, log ratio | Ordinary | 1 | 0.297187 | 0.313407 | +0.154872 | 12 / 12 |
| Linear, tanh | Ordinary | 1 | 0.488867 | 0.546132 | +0.283413 | 10 / 12 |
| Linear, tanh | With landmarks | 1 | 0.488867 | 0.546132 | +0.283413 | 10 / 12 |

Each count in the last column is out of 12. All seven constrained results had zero observed drift and equilibrium gap at stored precision, 12 absolute returns and 12 matched returns. The two linear comparisons repaired the **same** two absolute return failures on rows 2 and 5. Those small downward responses had been obscured by upward background drift. Every free result already reproduced the directions and qualitative recovery of the control-subtracted responses.

The best ordinary fit drifted to 0.344839 on an actually flat control. Both it and the constrained version passed every qualitative paired return check. A smaller excursion by the end of a maintained step is compatible with returning toward the wrong level. The original process and strict assessments of both log-odds fits remain unresolved on the upstream relay and accumulation requirements. A restorative equation alone does not settle the causal interpretation of its internal variable.

### Where did error increase?

The following decomposition is descriptive and was calculated **after** the fits were sealed. The ordinary and augmented comparisons each used the same best-NMSE slot in both arms. For each row, divide the change in its squared raw errors by the training variance, its number of post-start samples and the number of rows. Sum over disjoint regions using the original first sustained move in each matched event.

| Contribution to the change in mean training NMSE | Ordinary | With landmarks |
| --- | ---: | ---: |
| Stationary control | −0.000934 | −0.000660 |
| Prior to the move, through the last unchanged point | −0.000341 | −0.000255 |
| Sustained level, through the last pre-release knot | −0.001857 | −0.001728 |
| Remaining samples after that hold | +0.009912 | +0.010587 |
| Three other schedules outside the matched set | +0.007732 | +0.006443 |
| Total | +0.014512 | +0.014388 |

No intermediate ramp samples contributed. Nine of 16 event NMSEs improved in each comparison. Large errors on a few events outweighed the gains. For the ordinary fit, row 9 alone increased by 0.12822 in event NMSE, of which 0.12026 came after the held interval.

The fitted log-odds link gives a useful explanation. On each constant-input segment its output obeys \(\dot y=b\,y(1-y/M)(y_{\rm eq}-y)\) in solver units. In the ordinary comparison \(b\) increased from 1.89715 to 2.02552, \(y_{\rm eq}\) decreased from 0.34485 to 0.32682 in normalized units, and both caps \(M\) were close to 1. At the same high output \(y=0.7\), the resulting slope is −0.15873 versus −0.14149 previously. This accelerates decay on the high side. The changed input transform and post-release state also matter. These are fitted dynamics, with no claim of a globally best fit or an identified physical mechanism.

### Reproduction and limitations

Run the three commands above from the project checkout with the authenticated public and training ledgers available. The CLI requires those local inputs. It loads no new outcomes. Input digests are fixed in `scripts/stationary_control/run.py`. The local directory `output/orion-stationary-control-20261226/` contains the comparison manifest, native vectors, per-event errors, matched evidence and diagnostic figure. The stored JSON seals are

- `plan.json` — `78814d3acd3b620040d8f549eb94ae531997a8378a8a860339c7a9838543299f`
- `summary.json` — `53c64567c54c408bcaa7f2cd03718b996aaa65331c78e78ef520406b45975a18`

A separate verification and a cached rerun reproduced the summary seal. Keep the exact restriction conditional on an appropriate observation law and trustworthy stationary controls. For noisy records a model of measurement precision is needed. Generalization and effects on selection have not been tested here.
