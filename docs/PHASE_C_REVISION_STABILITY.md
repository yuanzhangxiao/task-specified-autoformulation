# How stable are the four nominated revisions under training event deletions?

**Keep the current pipeline.** None of the four edits established stable improvement within the remaining [matched comparison](PHASE_C_MATCHED_REVISIONS.md) budget. The checks were inconclusive for all four. In particular, failure of a control fit prevents attributing a discrepancy to the extra term.

## What the comparison tests

The six warnings among 25 locked decisions produced four fitted edits and two unchanged decisions. We left both unchanged decisions alone. We audited each fitted edit against a fresh refit of its existing equations on exactly the same retained training rows. Each pair started from the inherited parent coefficients with the new gain set to zero. The control held the new gain at zero. The revised fit could adjust it. Both arms preserved the initialization rules.

* Retain both members of every mandatory intervention pair. This keeps `train_015` and its control `train_003` together for T2-easy. The audit cannot measure generalization to a second administered-insulin intervention.
* Recompute scales, schedule support, losses and protections on the retained rows. Fix the two fit comparisons before scoring either deletion. Replay the omitted training events at two resolutions using the permitted initial information and inputs. Record each output's post-initial NMSE under the retained scales, using the same scales for both arms.
* Require an inner objective gain over the unchanged fit greater than `max(2e-8, 1e-4 × initial objective)`, compliance with the relevant guards, and lower omitted focus error. No other output mean or worst omitted event NMSE may increase. The worst event uses the mean over outputs. Both deletions must support the edit. A failed control, missing evidence, invalid comparison or unconfirmed optimizer endpoint leaves support unresolved. Numbers for failed safeguards are descriptive only.

This is a **conditional stress test**. The inherited parent, earlier protections and selected equation form, including any centering constants, already reflect the original training set, including the deleted events. We did not reuse fitted revised coefficients, regenerate the parent or repeat the edit search. No outer forecast scores entered this audit. Official validation and test stayed closed. These observations cannot establish prospective forecast accuracy or change a locked decision. The graph describes the existing equations and their consequences. It introduces no new edit policy.

## Within the original budget

We split the eligible training events into two complementary groups by hashing IDs and alternating ranks, always retaining the protected pairs. On each retained subset we took one nested, constrained sensitivity step for each arm and evaluated the nonlinear rollouts. A predicted reduction from the local approximation alone carries no evidentiary weight.

| Warning | Previous batches | Extra batches | What blocked support |
|---|---:|---:|---|
| CSTR-hard fold 0 | 362 | 0 | Neither half preserved the required schedule evidence. |
| CSTR-hard fold 1 | 357 | 46 | Both steps violated safeguards on both halves. |
| CSTR-hard fold 2 and full | 364 | 0 | Neither decision had an accepted edit. |
| T2-easy fold 1 | 973 | 22 | One invalid neutral comparison. Both steps failed safeguards on the other half. |
| T2-easy full | 973 | 26 | Same two failure modes, in reverse order. |

The original 1,024 rollout batches and 300 process CPU seconds per warning cover prior screening, control, nomination, fitting and all added probes and replays together. As in the matched study, shared loading and authentication of previously locked fits fall outside the meter. We used **94 extra batches, 385 trajectories and 8.11 CPU seconds** on top of 3,029 batches and 431.80 seconds. T2-easy had only 51 batches left per decision. No additional work was borrowed from other warnings.

The invalid T2 comparisons expose a complication in reusing a fitted parent. The original safeguards forbid any increase on each output's worst event and permit small increases elsewhere. Removing events can change which event is worst. For instance, in fold 1 the inherited glucose NMSE of 0.01109 on `train_010` exceeds the new cap of 0.01009, expressed here in the original fitting units. Both arms already violate that constraint with the added term switched off. This leaves the comparison unresolved. A future test could reserve work for restoring a feasible control before comparing equations.

## Separate nonlinear refit experiment

Here we removed only two events at a time, twice per edit. The two disjoint pairs came from a deterministic ordering filtered by retained input support. Each arm used one SLSQP start at the inherited parent with up to 160 calls. The revised search also protected the unchanged fit. The two deletions and both arms shared **an additional** 1,024 batches and 300 CPU seconds per case. This diagnostic explores what a more expensive check can see. It provides no evidence of independent multi-start convergence.

| Training subset | Events deleted | Result relative to refitting the same equations |
|---|---|---|
| CSTR-hard fold 0 | 003, 014 | No incremental gain, with temperature NMSE near 0.003125 for both. |
| CSTR-hard fold 0 | 000, 012 | Passed. Temperature NMSE fell from 0.00151925 to 0.00151488. |
| CSTR-hard fold 1 | 002, 004 | The revised solver reached its call cap without a retained fit. The diagnostic replay used the parent as fallback. |
| CSTR-hard fold 1 | 000, 012 | The fitting objective improved by 0.001103, but the edit lost peak timing on retained event 005 and raised omitted temperature NMSE by 0.00005774. |
| T2-easy fold 1 | 002, 004 | Insulin fitting improved by 0.00004965. Omitted glucose, insulin and disposal worsened by 0.00005533, 0.00002710 and 0.00006014. Worst event rose from 0.020442 to 0.020529. |
| T2-easy fold 1 | 000, 012 | Passed. Insulin fitting improved by 0.00005900. All three omitted means decreased, with disposal down by 0.00000112. |
| T2-easy full | 002, 004 | Omitted insulin and disposal improved, but glucose NMSE rose by 0.00000362. |
| T2-easy full | 001, 014 | Omitted glucose and insulin improved, but disposal NMSE rose from 0.00246514 to 0.00247098. |

**No edit passed both checks.** Of eight comparisons, two passed, five failed stability and one was unresolved. All four T2 comparisons had confirmed solver endpoints and met the fitting safeguards. All four lowered the fitting objective. Only one preserved every omitted output. The changes are small in absolute terms and the checks reuse many events, so the counts do not measure a failure probability.

This separate audit cost 979 batches, 13,629 trajectory simulations and 405.88 CPU seconds. A prospective experiment should reserve part of the original budget before screening if it requires nonlinear resampling.

## Reproduce or resume

Use the same protected rehearsal and sealed matched fit ledger as the previous comparison. Run the following from the checkout. Each warning is a separate checkpoint. Use new output paths if inputs, implementation or policy change.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
pr=output/protected-rehearsal-20261217/rehearsal
base=output/orion-matched-20261218/fit
dest=output/orion-stability-20261218
.venv/bin/python -m scripts.stability_revisions --source "$pr" --matched "$base" --out "$dest/local" --workers 2
.venv/bin/python -m scripts.stability_revisions --source "$pr" --matched "$base" --out "$dest/warm" --workers 2 --warm
```

The [local ledger](../output/orion-stability-20261218/local/summary.json) and [nonlinear ledger](../output/orion-stability-20261218/warm/summary.json) identify each result under `<benchmark>/<fold>/result.json`. The `groups` array records the fit and omitted IDs, both parameter sets when available, stopping and guard outcomes, and per-event output errors under `check.held`. Timing is recorded separately.

Resuming preserved the summary hashes. The sealed content identifiers start with `f63eef516147` and `5d8e1bb402b2` for the local and nonlinear audits respectively.
