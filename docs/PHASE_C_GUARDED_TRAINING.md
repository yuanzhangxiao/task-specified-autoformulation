# Guarding rare responses during fitting

December 17, 2026 · [Earlier numerical audit](PHASE_C_MILESTONE_B.md) · [Astra’s parallel revision study](PHASE_C_RESPONSE_REHEARSAL.md) · [Training curves](../output/orion-guarded-training-20261217/guarded-training.pdf)

**Keep T2 in development.** An equation can produce the measured intervention response, yet a fit that emphasizes mean error can lose that response. The experiments below separate three questions. Does the training complement contain the comparison? Can the equations reproduce it? Can the optimizer reliably retain it with all supported parameters free?

All comparisons used public training events. The motivating examples were already seen during development. Neither a passing training diagnostic nor agreement from two starts establishes generalization, global optimality or unique parameter identification. Official validation and test were closed.

## What the integrated trainer now does

Enable `--guarded` in [the trainer](../scripts/run_integrated_training.py) or [the joint rehearsal](../scripts/run_joint_rehearsal.py). This is an opt-in development policy. It leaves the original thresholds and public requirements intact. Existing structural exclusions and repair paths take priority.

1. **Before construction**, inspect the input schedules in the fitting complement. A required input that is absent or constant, or a unique exposure without a matching schedule under the current comparison rule, causes an explicit abstention. Report the driver and reason. An evidence gap by itself does not challenge the prompt.
2. **During fitting**, check each replayable pooled endpoint and protected checkpoint inside observation intervals. If the target has a scalar stable affine equation with piecewise linear forcing, check the analytic extremum as well as the interval endpoints. For coupled or nonlinear equations, subdivide each interval into 16 parts and replay numerically. This last check can miss narrow violations. The interval calculation interpolates supplied signals only.
3. **Repair an interior domain failure** by adding the offending time and nearby points to the domain constraints. Give those extra evaluations zero weight in the data objective. One correction can use the remaining budget for that start. Check again independently and retain a safe repair ahead of an unsafe tie. The final checks also run on the exported forecast using only allowed initial observations. Hidden upstream storage violations can veto a forecast. The correction currently constrains output levels and contributions directly, so it may fail to repair an upstream-only violation.
4. **Measure the response** by differencing comparable events after the input change. For each informative mandatory contrast, split the observed difference at its largest absolute excursion, recovery and first sign reversal if present. Provide signed errors and an equal share to each nonempty phase of the extra response loss. This prevents a long quiet tail from dominating the rise and the reversal. The existing event, target, direction, landmark and whole-trajectory protections remain.
5. **Probe the existing terms first.** When only one event has a nonzero driver and the graph allows isolation, compare a direction-adjusted reference with a refit of only its local input gains. Use the nominal and zero gains. If necessary, use the remaining calls to attempt the existing peak and relative waveform constraints explicitly. Require agreement at the retained terminals, independent replay at two resolutions and equality of every unexposed trajectory to the direction-adjusted control. Failure of a constrained search does not prove infeasibility.
6. **Test a timing edit only on repeated evidence.** Both starts on both grids must show a weak rise and a slow recovery. For a recognized relaxation with a direct gain, add a separately adjustable decay time. A favorable probe only buys an all-coefficient trial against an unchanged-equation restart. A numerically unresolved parent stays unresolved. No restricted checkpoint enters the forecast pool.

The [probe](../scripts/guarded_response.py) allows up to two arms with two starts and 120 evaluations per start, further limited by the registered fitting allowance. Work totals include these calls. The joint policy charges each unchanged or edited trial separately, up to 1,500 search calls per start and a further 500 per start on retry. Independent replay and sensitivity work are separate from search calls. Equal evaluation caps do not imply equal compute costs.

### Why the timing edit works

Suppose an equation contains a relaxation and a direct input,

\[
  \dot y = k(F-y) + a u.
\]

The [graph edit](../src/autoformalism/research/response_timescale.py) introduces one zero-initialized state and one rate,

\[
  \dot z=u-\lambda z,\qquad
  \dot y=k(F-y)+a u + a(k-\lambda)z .
\]

Then \(y-a z\) follows the original relaxation toward \(F\). Choosing \(\lambda=k\) recovers the original equation exactly. When \(u\) is zero throughout, the new state stays zero. In a coupled system, other effects can still propagate via \(F\). The runtime checks the graph and numerical replay instead of assuming causal isolation.

## Results

### Coverage and controls

On both T2 tasks, fold 2 withheld the comparison event `train_003`, and fold 3 withheld the unique infusion event `train_015`. All four decisions now stop with zero fits and zero search calls. The withheld events still count in the denominator. Under this rule at most eight of sixteen events per T2 task have a qualifying training complement. More optimization cannot supply the missing experiment.

Guarded training, including the full panel and four folds per control, reproduced the earlier scores on omitted training events. CSTR-easy covered 16/16 with mean NMSE 6.4194 × 10⁻⁸. Coupled basins covered 6/6 with mean NMSE 1.2521 × 10⁻⁵. All ten selected exports passed the independent mechanism checks. Training and scoring resumed with the same receipts. This check did not repeat CSTR-hard or the other T2 folds.

### T2-hard and the interior minimum

For p00, `train_005`, the previous protected fitting procedure reached about −0.184 pmol/L. With the new response loss, protected start 1 reached **−0.30263 at minute 6.720** before exchanging constraints. The correction spent 30 more evaluations, 197 total, and brought the analytic minimum to **+0.001095 at minute 6.722**. This is a small feasibility margin. The observed level at minute 7 was about 25.77 pmol/L.

Both protected starts terminated with acceptable domains and training NMSE 0.68793 and 0.68364. The original pooled endpoints lacked terminal confirmation. The other parent p01 reached 0.12449 on its replayable pooled start but still dipped to −0.13445 between readings. No model qualified. Domain repair and accurate prediction are distinct.

### T2-easy and the single informative pair

Differences below are insulin in `train_015` minus `train_003`, in pmol/L. Relative waveform error divides RMSE by the RMS of the observed difference from minute 30. The input schedules match apart from administration, but tissue glucose and endogenous production also change. These measurements cannot isolate the causal contribution of infusion alone.

| Training comparison | Minute 44 | Minute 60 | Relative waveform error |
|---|---:|---:|---:|
| Observed | +15.992 | −1.656 | 0 |
| p01, original fit | +0.405 | — | 0.867 |
| p01, existing gains refitted | +9.062 | +4.177 | 0.681 |
| p01, separate decay rate | +12.794 | +1.332 | 0.305 |
| Astra p00, immediate and filtered terms | +15.734 | −1.223 | 0.114 |
| Astra p00, earlier unrestricted retry, start 0 | +15.054 | −15.272 | 1.395 |

For p01 the explicit peak constraint moved the restricted response from +12.599 to +12.794, barely satisfying the 20% relative error limit. Its first sign reversal was at minute 67 versus 56 observed. It passes the two aggregate response tests but still has the wrong sign at minute 60. The separate rate was 0.571 per minute versus 0.0246 for the underlying relaxation. The p00 graph lacks a direct gain on this target, so the same rule declines the edit there. Its gain refit reached +9.015. The 15 unexposed curves stayed identical to the control **after** correcting the meal gain. For p01 this correction alone changed the minute-44 difference by less than 0.0001 pmol/L.

The short [release diagnostic](../scripts/check_guarded_response.py) let the remaining coefficients move under the same protected objective for 120 calls per start. It retained the restricted vectors when the budget ran out. Identical retained vectors in that situation cannot certify convergence.

The fresh integrated run from the public prompts reproduced both saved-parent probe menus exactly. It tested two unchanged graph restarts and one graph with separate decay. All 12 resulting search and retry vectors failed resolution checks on their optimization grids. [Holding the parameters fixed and doubling the resolution](../output/orion-guarded-training-20261217/resolution.json) recovered a stable replay for all 12. Eleven still failed the mandatory response test. The remaining p01 timing trial reached 0.01121 mean NMSE. [Glucose NMSE](../output/orion-guarded-training-20261217/preservation.json) increased from 0.006996 to 0.008425 relative to the restricted start, and several meal comparisons deteriorated. All 12 had stopped on their search budgets. The run abstained. The 16,502 training evaluations include 498 restricted probe calls.

### Protecting Astra’s combined model

After renaming the added memory, its rate and its gain, Astra’s p00 and p01 have the same equations and initializers. Their fitted parameters differ. Count this as one family with two initial solutions. In p00 the added forcing on insulin is approximately

\[
12.232 u - 13.047 z,\qquad \dot z=(u-z)/2.958.
\]

The positive direct term acts immediately. The negative term builds more slowly and remains after the input ends. It can help the insulin difference reverse sign. The gains are independent here, whereas the simpler timing edit ties the compensating gain to the change in rate.

The [continuation study](../scripts/continue_guarded_response.py) is a separate training-only diagnostic. It replays each verified receipt before fitting. For every informative mandatory contrast, the mean squared error within each observed phase is divided by the squared observed peak. The allowed normalized phase error is at most 1.10 times the restricted value plus the existing numerical allowance of 2 × 10⁻⁸. Event losses and previously successful response checks are protected as well. The 10% allowance is a development setting inherited from the per-target loss policy.

All 31 supported coefficients are free. Start 0 is the restricted vector and start 1 uses the regular seed-100 perturbation. The first budget is 1,500 calls each at eight substeps. If needed, retry with up to 500 calls each at sixteen substeps. The same evaluation ceilings were used for Astra's earlier confirmation. The optimizer and cost per evaluation differ. A failed or inconclusive trial leaves the restricted vector available for diagnosis only.

| Initial solution | Calls, first two starts | Range of insulin difference at 44 | Relative waveform RMSE | Direct meal gain after release |
|---|---:|---:|---:|---:|
| p00 combined | 1,153 and 925 | 15.836–15.837 | 0.1182–0.1186 | −1.071 and −0.844 |
| p01 combined | 1,480 and 636 | 15.837–15.842 | 0.1183–0.1186 | −1.042 and −0.936 |

All four first-pass optimizations terminated successfully. Each lost the positive meal-to-glucose effect when the direct gain moved from +0.01133 to a negative value. Finer replay also found individual protection failures, including disposal on `train_011`. The four finer retries each consumed 500 evaluations and returned their original restricted parameters exactly. The total cost was 3,078 calls on p00 and 3,116 on p01. Both outcomes are **unresolved, retain the restricted vector for diagnosis**. No forecast was selected.

[Restoring only the reversed coefficient](../output/orion-guarded-training-20261217/orientation.json) on start 1 of each first pass repaired the local direction and positive intervention checks. The resulting mean NMSEs were 0.012184 and 0.012194. Individual trajectory and tail protections still failed. This is a fixed-vector diagnostic. It does not show whether optimizing inside a justified sign constraint can satisfy every protection.

**Next test.** Establish sign constraints during optimization where the public task and the parsed equation justify the sign of an individual term. A required positive total effect alone does not imply that every direct gain must be positive. In ambiguous cases keep the total intervention check, and compare a sign-constrained candidate as a hypothesis. Include numerical slack for the finer replay. Compare against the same two restricted references and budgets before requesting another equation revision.

[Handoff to Astra](../work/agent-comms/2026-12-17-orion-guarded-training.md) · [Training differences](../output/orion-guarded-training-20261217/pulse.csv) · [Interior trajectory](../output/orion-guarded-training-20261217/interior.csv)

## Reproduction

Run from the project root in the project Python environment. The source directories refer to the original sealed development studies. Use a separate output directory. The same command verifies completed checkpoints and resumes unfinished stages.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MPLBACKEND=Agg
export OUT=output/orion-guarded-training-20261217
original=output/joint-training-20261217
astra=output/response-rehearsal-20261217

for task in t2-easy t2-hard; do
  python -m scripts.run_integrated_training --guarded --task "$task" --root "$OUT/fresh/$task"
done
for index in 0 1; do
  python -m scripts.check_guarded_response --task t2-easy --index "$index" \
    --source "$original" --root "$OUT/released/p0$index"
done
python -m scripts.continue_guarded_response --source "$astra/diagnostics/t2-easy.json" \
    --root "$OUT/continuation" --workers 4
python -m scripts.report_guarded_training --root "$OUT" --astra "$astra" --probes "$OUT/released"
```

To reproduce the ten control decisions and the four blocked complements, use the same environment.

```bash
python -c '
import os
from pathlib import Path
from scripts import run_joint_rehearsal as j, score_joint_rehearsal as s
root = Path(os.environ["OUT"])
tasks = ("basin", "cstr-easy")
j.run(root/"controls", workers=3, tasks=tasks, guarded=True)
print(s.run(root/"controls", tasks=tasks)["artifact_sha256"])
for task, case in j.plan(("t2-easy","t2-hard"),guarded=True)["cases"].items():
    for fold in ("fold-2","fold-3"):
        result=j.engine.run(root/"missing"/task/fold, task, guarded=True,
                            omit=tuple(case["splits"][fold]))
        print(task, fold, result["reason"], result["work"])
'
python -m scripts.review_joint_rehearsal --root "$OUT/controls"
```

For a separate complete development rehearsal, use `python -m scripts.run_joint_rehearsal --guarded --workers 4 --root "$OUT/whole"` followed by `python -m scripts.score_joint_rehearsal --root "$OUT/whole"`. The experimental continuation diagnostic is deliberately separate from that policy.
