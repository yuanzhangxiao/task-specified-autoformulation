# Can a fitter finish existing equations before searching more of them?

[Protected procedure](PHASE_C_PROTECTED_REHEARSAL.md) · [Earlier width comparison](PHASE_C_BREADTH_PANEL.md) · [Paired training lock](../output/orion-adaptive-20261218/training/locked.json) · [Assessment and work](../output/orion-adaptive-20261218/scores/summary.json)

**Keep the current protected fitter as the default.** The experimental fitter reproduced or improved the average error of every issued event and confirmed two additional numerical fits. It used 17.0% more optimizer evaluations, forecast no additional events and still left T2-hard unassessed. Its most useful finding is where a fixed stage limit can cause the pipeline to ask for more fitting even when the equation is ready for review.

## Forecasts on omitted training events

The fresh control reproduced all 25 earlier decisions, including the selected equations, coefficients and numerical resolutions. The two new arms agreed on 24. One group of four T2-easy events changed its model. All five all-training decisions stayed the same.

| Task | Events forecast by both | Control mean NMSE | Adaptive mean NMSE | Control calls | Adaptive calls |
|---|---:|---:|---:|---:|---:|
| Coupled basins | 6/6 | 1.25208e-5 | 1.25208e-5 | 364 | 364 |
| CSTR easy | 16/16 | 6.41941e-8 | 6.41941e-8 | 13,729 | 20,389 |
| CSTR hard | 16/16 | 0.03407747 | 0.03407747 | 86,759 | 88,946 |
| T2 easy | 4/16 | 0.00701105 | 0.00697530 | 33,613 | 48,228 |
| T2 hard | 0/16 | — | — | 24,323 | 27,906 |
| Issued events | 42/70 | 0.01365143 | 0.01364802 | 158,788 | 185,833 |

Costs include the fits on all training rows. Each mean covers only the issued events in its row. For each arm, 11 decisions took the ordinary route, six carried warnings and eight abstained. All 17 issued models passed the separate pathway review. Ten events still missed at least one extremum. The worst event was CSTR-hard `train_010` at 0.31443 in both arms. Only the first three tasks passed the complete panel.

**T2 easy, fold 1.** The original first start of `p00` failed the numerical-resolution check at 1,000 calls. All 29 evaluations at the second start failed even though the solver reported a small gradient. The control therefore had no usable checkpoint for this parent. In the adaptive run, 500 calls at finer resolution rescued the first start's replay at training NMSE 0.012176. The second still lacked verified resolution. This is an intermediate checkpoint, insufficient to issue a forecast. It supplied a reference for the existing response-repair step.

Both parents could now try an immediate plus a delayed input effect. The [training comparison](../output/orion-adaptive-20261218/training/adaptive/t2-easy/fold-1/trials) preferred `p00` at relative response RMSE 0.11110 over `p01` at 0.11479. The control could only try `p01`. Both selected revisions passed their own protected two-start confirmation and retained a warning for recurring trajectory errors. This separates the value of getting a usable intermediate trajectory from the stronger evidence required for prediction.

All four event averages improved, by 0.51% in the mean. All three output averages improved, but glucose error rose from 0.007003 to 0.007104 on `train_001` and disposal error rose from 0.005928 to 0.005968 on `train_007`. These are two regressions among twelve event-output comparisons. The existing checks guard average error by output, worst event, coverage, extrema and pathway verification. They do not guard every individual reading. The four forecasts share one fitted model and none tests a new administered-insulin schedule.

Of 28 abstentions, 16 came from omitting the only informative input schedule or its control in a required training comparison, eight in each T2 task. The other 12 had no eligible fit. Improving optimizer convergence alone cannot restore the missing evidence.

## Which numerical changes helped?

* **Protected fitting.** Among the same 90 original or revised candidates, numerical agreement rose from 42 to 44. The adaptive run also attempted one additional, unresolved revision. Both newly confirmed fits concerned CSTR-hard `p00-r01`. On fold 0 the overall solves finished in 161 and 163 calls. The fixed cap stopped both protected solves at 500. With access to unused calls they finished in 1,147 and 932. On the full fit, both protected retries had stopped at 166. They finished in 270 and 269. Both decisions moved from further numerical work to equation review for a repeated feature discrepancy. Neither displaced the selected forecast.
* **Feasible starts.** Eight recovery attempts, including retries, used 26 probes. Only one returned a verified checkpoint on the same grid, the second start of T2-easy `p01` in fold 1. Its original 30 evaluations had all failed. The pooled loss improved slightly, but the search still reached its limit. The change of parent above came through a separate finer-grid replay. Missing pooled replays across retained fits fell from 18 starts to 17. The counts combine candidates and retries with different opportunities for recovery.
* **Continuing the overall solve.** All ten accepted continuations were on CSTR-easy. All ten reached their new limits. That task used 6,660 extra evaluations including retry differences, with no change to any forecast. Lower checkpoint loss alone is a weak reason to keep spending.

The fixed and adaptive runs used 9,252 and 9,678 separate sensitivity calls. CPU time increased from 9,183 to 10,288 seconds, about 12%. Summed job durations were 10,968 and 12,418 seconds. The adaptive run spent 15,184 evaluations above the ordinary overall-stage shares and 6,145 above the protected shares. The difference in total work also reflects changed downstream fits, probes and retries. These figures measure matched maximum allowances with different actual expenditures.

The next comparison should isolate fine-grid recovery and transfers into protection, then test uninterrupted solves against an explicit retry reserve. Measure the return per evaluation before widening the menu. Require independent agreement, preserve the previous protections and separately report individual output regressions. There is no automatic promotion from this study.

## What changes inside the fit

Each candidate has two starting vectors. Each start normally spends up to two thirds of its evaluation allowance on overall trajectory error. The remaining third is reserved for a second solve that targets discrepancies such as extrema and rare input responses while limiting damage to other outputs and events. A flat arithmetic penalty can look converged to a numerical optimizer. A fixed stage limit can also stop a promising solve even when the next stage has no work.

The [experimental option](../src/autoformalism/research/adaptive_fitting.py) acts only within one start of one candidate on one fitting subset. The ordinary path stays available as the control.

1. **Restore a usable start.** If the original solve returns no feasible parameter vector, [probe](../src/autoformalism/research/feasible_starts.py) along the segment back to the declared parameters and then toward the other registered starting vector. Keep 1/2, 1/4, 1/8 or 1/16 of the original displacement from each reference in that order. Only free coordinates move. For at least one coordinate the new start must differ from each reserved vector by at least 1% of the largest of the parameter unit and the two coordinate magnitudes. This avoids duplicate starts. The other start's fitted answer never supplies a destination. The first admissible probe starts a fresh optimization if there is room for a residual and a finite-difference Jacobian. Failed searches and probes consume calls.
2. **Allocate the remainder.** A failed solve or unresolved numerical resolution can use the reserve. If both starts replay and neither needs protection, a capped overall fit can continue from its endpoint. Keep the old endpoint unless the continuation replays, preserves the guards, needs no new protection and has no higher training error. When protection is needed, each start can use its own unspent calls for it. The fitter cannot transfer calls between starts, candidates or retries. If a required stage cannot run, agreement remains unconfirmed.
3. **Verify before use.** The [same admission procedure](../src/autoformalism/research/candidate_fitting.py) applies in both arms. Both terminal fits must match their saved checkpoints, replay with the required protections and agree in the applicable losses within 5% plus an absolute 1e-8. The fitter also checks numerical resolution, public domains, trajectory features and required input effects. Agreement measures reproducibility from two starts. It cannot certify a global optimum or unique coefficients.

These rules use numerical outcomes, parameter metadata and observed discrepancies. They make no decisions based on benchmark, variable name, specific event, measurement time or physical unit. The [revision graph](PHASE_C_REVISION_PATHS.md) remains descriptive.

## Complete paired experiment

The [runner](../scripts/run_adaptive_rehearsal.py) constructs both arms afresh from public training data. Each task has four fitting subsets that omit disjoint groups and one fit on all training events. The pair must agree on input rows, omitted IDs, opportunity screen and parent identities. The two-parent menu, one revision round, warnings, targeted response repairs and downstream protections stay active in both. Each ordinary candidate fit has two starts of up to 1,500 evaluations and up to 500 more per start on the bounded retry. Both arms have identical allowances for later probes and response recovery. Actual work depends on stopping times and which branches qualify.

The [scorer](../scripts/score_adaptive_rehearsal.py) requires both training locks, verifies the fitting receipts and evaluates each omitted group once per arm. Every prediction uses the allowed initialization and input schedule. Subsequent observations enter scoring only. Exclude time zero, divide each target's squared errors by its variance on the fitting subset, then average targets and events equally. The full fit contributes to eligibility only. Missing forecasts reduce coverage. A conditional mean on issued events does not measure the unserved events.

Compare paired errors only on common events. A change in coverage precludes passing the unchanged-panel comparison. For the same events, retain the existing guards for average and worst error, individual outputs, extrema, landmarks and pathway verification. A lost full fit is also a failure. An empty comparison supplies no evidence of equivalent predictions. These are development folds examined in earlier studies. Neither validation nor test enters the experiment.

The work ledger counts failed attempts, retries, revisions and discarded candidates. Transfer and probe counts for the adaptive algorithm are already included. Sensitivity work is reported separately. CPU seconds include completed child processes. Per-subset elapsed seconds sum concurrent jobs and are machine-dependent.

## Tighter budgets on earlier winners

The [allocation check](../scripts/stress_adaptive_allocations.py) takes every winner of the earlier two-parent strict search and refits its equation under the caps at widths 12 and 24. Ordinary results must reproduce the saved controls exactly. There are five basin winners, five CSTR-easy winners and one CSTR-hard winner. There were no strict T2 winners. These conditional comparisons cannot measure screening or forecast coverage.

A separate [uninterrupted solve check](../scripts/check_contiguous_fits.py) runs the same numerical kernels with the entire per-start cap available to the initial solve. If both starts agree, any required protected fit gets what remains. There is no reserved retry. Compare each attempt with the larger-budget winner, including fitted parameters, termination, call counts and independent replay. The only omitted field is a point error added at subsequent ranking. The diagnostic cannot select a model or issue a forecast.

| Calls allowed per candidate | Fixed split, eligible | Adaptive split, eligible | Uninterrupted, reproduced both starts |
|---:|---:|---:|---:|
| 1,502 | 10/11 | 10/11 | 11/11 |
| 1,170 | 10/11 | 10/11 | 10/11 |

In [44 full refits](../output/orion-adaptive-20261218/stress/summary.json) the two policies gave identical training errors and eligibility. Each spent 1,984 calls at the larger cap and 1,654 at the smaller cap across the 11 winners. In [22 additional checks](../output/orion-adaptive-20261218/contiguous/summary.json) the ten basin and CSTR-easy cases reproduced both earlier endpoints at either cap. The difference was CSTR-hard fold 3.

**Why the split matters.** For this case the 1,502-call budget gave each start 751 evaluations. The split earmarked 376 for overall error, 188 for feature protection and 187 for a finer retry. Both policies used 1,500 calls in total. The two overall solves ran out of calls before convergence. Neither the unused two calls nor the finer retry restored agreement.

The [uninterrupted check](../output/orion-adaptive-20261218/contiguous/cstr-hard/fold-3/12.json) used 554 + 190 evaluations on the first start and 488 + 191 on the second, 1,423 in total. Both reproduced the original endpoints and protected replays exactly. At the [smaller cap](../output/orion-adaptive-20261218/contiguous/cstr-hard/fold-3/24.json) the same overall solves left 31 and 97 calls for protection. Both protected solves stopped at their limits. This distinguishes premature restarts at one cap from insufficient room for this particular solver path at the other. It establishes neither a minimum cost over all algorithms nor the safety of spending every retry reserve up front. The check was designed after observing the failure and supplies no new forecast.

## Reproduce and resume

Run from the recorded checkout with the public training files. The two allocation checks also require the earlier width study's sealed search directory. All commands resume from registered receipts and reject a change in identity. Use new output paths when changing the registered implementation.

```bash
set -e
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MPLBACKEND=Agg
dest=output/orion-adaptive-20261218
source_dir=output/orion-breadth-20261218/search
.venv/bin/python -m scripts.run_adaptive_rehearsal --root "$dest/training" --workers 8
.venv/bin/python -m scripts.score_adaptive_rehearsal --root "$dest/training" --out "$dest/scores"
.venv/bin/python -m scripts.stress_adaptive_allocations --source "$source_dir" --out "$dest/stress"
.venv/bin/python -m scripts.check_contiguous_fits --source "$source_dir" --stress "$dest/stress" --out "$dest/contiguous"
```
