# Whole-trajectory forecasts and automatic response revision

December 17, 2026 · [Forecasts, training differences and equations](../output/response-rehearsal-20261217/REPORT.html) · [Earlier CSTR experiment](PHASE_C_FORECAST_ACCEPTANCE.md) · [Orion's numerical review](PHASE_C_MILESTONE_B.md)

## What changed

We used the same policy on five public tasks, reusing the sealed parent search from the joint rehearsal. There were 20 decisions on training subsets and five decisions on all training events. We kept mechanism checks, mandatory response evidence, numerical agreement and physical bounds. We changed how to handle an otherwise acceptable model with a recurring error at a peak or dip. It may now forecast with a warning. A second change added a bounded revision for a weak response to a rarely varied input, including inputs already present in the equations.

Each event is a complete trajectory under one schedule. A fixed partition based only on event identifiers assigns each event to one of four groups. For each group, construct and fit on the rest. Lock one model or abstain for the entire group before scoring any omitted targets. The model uses the supplied signals and allowed initial observations and receives no later target observations. Independently require an eligible model fitted to all training data. Validation and test stayed closed. These are development results on previously studied events.

| Task | Omitted trajectories forecast | With warnings | Mean NMSE | Worst NMSE | Events with a missed extremum | All-training fit |
|---|---:|---:|---:|---:|---:|---|
| CSTR-hard | 16/16 | 12 | 0.034077 | 0.31443 | 7 | With warning |
| CSTR-easy | 16/16 | 0 | 6.42e−8 | 2.30e−7 | 0 | Yes |
| Coupled basins | 6/6 | 0 | 1.25e−5 | 2.51e−5 | 0 | Yes |
| T2-easy | 0/16 | 0 | — | — | — | No |
| T2-hard | 0/16 | 0 | — | — | — | No |

All 15 accepted fits passed the independent pathway review after selection. That review does not establish physical identifiability. An incomplete panel has no overall mean. The original CSTR-hard figure of 0.01448 described just one group's four forecasts. The data-dependent ability to produce a model can bias that conditional mean even though no omitted outcomes entered selection.

### Why use an absolute NMSE rule?

For each event and target, average the squared errors after time zero divided by the variance scale from that fit's training data. Average these losses equally across events and targets. We retained the earlier experimental ceiling of 0.10. For a single series, this means an RMSE of at most 0.316 training standard deviations. A mean ceiling allows worse individual events, including train_010 on CSTR-hard. The report includes worst and per-event errors. A critical outcome may need a separate, prespecified constraint. The threshold is a design choice. It provides no statistical guarantee.

Persistence remains a diagnostic. A fitted linear model remains a useful comparison, especially when the response is nearly linear. No relative gain is required. In the earlier, separate leave-one-event-out sensitivity check, 15 schedules were used to fit parents for the sixteenth, rotating over all 16. The warning rule forecast all 16 at mean 0.032305. The strict rule still admitted none. That exercise checked sensitivity to training size and grouping, with parent search only. It did not give us 16 new data points.

### Decision problem

Suppose the two actions are to forecast or to decline. A forecast incurs normalized loss L plus a penalty λ for any missed extremum, indicated by M. Declining costs a. With information available at decision time, forecast if the conditional expectation of L + λM is below a, subject to the hard constraints. The following retrospective comparison can be computed even without a calibrated model of that expectation.

If only the actions on S change from decline to forecast, the empirical loss difference on N events is

$$
\Delta R=\frac{1}{N}\sum_{i\in S}(L_i+\lambda M_i-a)
=\frac{|S|}{N}\left(\bar L_S+\lambda\frac{\sum_{i\in S} M_i}{|S|}-a\right).
$$

All unchanged terms cancel. Here the 12 additional CSTR-hard events had total loss 0.487335 and five misses (train_005, 010, 012, 013 and 014). A peak and dip miss on the same schedule count once. We use the existing 20% excursion rule with a noise floor and neighboring confirmation. Thus on these data the break-even price of declining is 0.040611 + (5/12)λ. Recompute the averages for any new panel. The user sets a and λ according to the consequences, or we report a range of decisions. Neither follows from trajectories alone. The formula compares fixed policies on recorded outcomes. The overlapping folds do not give independent future-risk guarantees.

## One automatic revision rule

1. Check whether the required schedule comparisons exist before spending the fitting budget. Return an evidence gap when a comparison is mandatory and unavailable. Keep an explicit specification contradiction distinct from missing evidence.
2. Use the original constructor, protected fitting and revision first. Permit a warning only for the single recurring-feature reason, with every other check retained. Screen declared target domains at eight subdivisions per sample interval. This is a numerical screen, not a proof between samples.
3. For a declined parent with a reproducible trajectory, find its strongest unresolved mandatory rare input contrast. The diagnostic needs exactly one exposure from zero and a matched control. Let u be that input. Require separately adjustable additive gains. Skip unsupported structures, including conserved transfers. Align eligible gains with the existing local sign assumptions and reject any resulting loss of protected behavior.
4. Refit isolated gains first. If inadequate, compare an immediate term b u, a filtered term c z, and their sum with dz/dt = r(u − z), r positive and z initially zero. Count an existing direct term once. Bound the time constant between the largest sample interval and median observation span. Optimize from two starts with at most 120 calls each. Verify at two resolutions. Preserve the unexposed curves exactly relative to the sign-adjusted control and check protected losses relative to the original parent.
5. Rank passing restricted solutions by error in the trajectory difference relative to its RMS, then training NMSE, parameter count and stable identifiers. Nominate at most one for a normal two-start refit of all supported coefficients, with 1,500 calls per start and up to 500 more per start on retry. Check the parent and recovered response again before admission. A restricted fit alone can only be exported for diagnosis.

The revision receives no benchmark identifiers, hand-picked pairs, target names or fixed times. The underlying interpreter and vocabulary still reflect prior development. The schedule and grammar restrictions limit the cases addressed. This rehearsal used verified parent receipts, with no new LLM calls. Its extra search budget precludes claiming greater efficiency at equal cost.

## What the training evidence says about T2

The algorithm selected train_015 minus train_003. The observed plasma insulin difference had its largest magnitude at minute 44. Tissue glucose and endogenous glucose production changed too. These are training differences for a single administration schedule, with no independent confirmation of causality or transfer.

| T2-easy, full training, parent p00 | Difference at 44 | Difference at 60 | Relative RMSE from 30 |
|---|---:|---:|---:|
| Observed, pmol/L | +15.992 | −1.656 | — |
| Refit existing gains | +8.476 | +3.988 | 0.690 |
| Immediate | +8.601 | +3.861 | 0.674 |
| Filtered | +8.813 | +1.320 | 0.535 |
| Both | +15.734 | −1.223 | 0.114 |

The combined edit adds approximately 12.232 u − 13.047 z to the insulin derivative, with a 2.958 minute time constant. It captures the rapid increase followed by a reversal. The original p00 response was +1.354. The second parent p01 improved from +0.405 to +15.728 with the same type of edit. Both restricted solutions passed the independent pathway review. Their training NMSEs were 0.012106 and 0.012110. The orientation step changed a meal gain in the glucose equation before the infusion gains were fitted. The unchanged-curve result on the 15 events without administration is relative to that corrected control.

The full refit of p00 failed the resolution check on both starts and both retries. After locking decisions, we reran each vector unchanged at finer resolution. All four then passed the resolution check but lost the response over time. The full-training attempt with the lowest replayed NMSE (0.012021) predicted +15.054 at minute 44 and −15.272 at minute 60. That is a slightly better mean with a much worse reversal. Preserve the entire response during fitting. Merely increasing integration resolution cannot restore it.

In T2-hard the restricted full-data response reached +15.941, but mean training NMSE was 0.1246 and predicted insulin reached −0.123 at time 5.75 on train_005. In both tasks one fold withholds the only administration and another withholds the only matched comparison. Four of eight T2 folds therefore abstain before fitting, avoiding 17,717 calls counted in the earlier rehearsal. The other four lack an eligible fit. The missing comparison limits what this particular decision rule can certify. It does not disprove the specification.

### Why the older +15.859 result is reproducible

The [December 12 search](PHASE_C_INPUT_DISCOVERY_EXAMPLE.md) considered 24 parents. Candidate 16 omitted the input and used a restricted edit. The joint search used two different starting equations and requires a further unrestricted confirmation. We regenerated the older candidate, verified the original receipt and varied only its fitting seed from 100 through 109. Every seed selected the combined revision with identical fitted coefficients and +15.859475 at minute 44. The data-based first start alone with 500 evaluations reproduced the result. The second start perturbs coefficients pseudorandomly. A fixed search and seed are repeatable here. This sensitivity check on one parent cannot estimate the probability of finding a good model in another search.

## Reproduction

Run in Bash from the root with the project environment active and the original training receipts available. To isolate concurrent fitter development, snapshot only the input source and scripts at 315b38a0. Add the new entry points. Keep independent review files out of the constructor. Omit the reuse flag for both stages to build fresh parents in a new output directory. Keep the reuse setting identical on resume.

```bash
set -e
r=output/response-rehearsal-20261217
pack="$PWD/$r/runtime"
mkdir -p "$pack"
git archive 315b38a0 src scripts | tar -xf - -C "$pack"
cp scripts/{run_response_rehearsal,response_trials,forecast_decision,forecast_domain,score_response_rehearsal,audit_response_replay,report_response_rehearsal,check_response_starts}.py "$pack/scripts/"
export PYTHONPATH="$pack/src:$pack" PYTHONSAFEPATH=1
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
reuse=(--reuse output/joint-training-20261217)
python -P -m scripts.run_response_rehearsal --root "$r" "${reuse[@]}" --workers 7
python -P -m scripts.audit_response_replay --root "$r" "${reuse[@]}"
python -P -m scripts.check_response_starts --root output/response-starts-20261217 --task t2-easy --index 16 --count 10
python -P - <<'CONTROL'
from functools import partial
from pathlib import Path
from scripts import check_response_starts as check
root = Path("output/response-starts-20261217")
plan = check.sealed_read(root / "plan.json")
assert check._code() == plan["code"]
_, contract, train, original = check._panel(check.study.ROOT, "t2-easy", 16, 10)
spec = check.sealed_read(root / "inventory.json")["result"]["shortlist"][15]["spec"]
assert check.content_hash(spec) == plan["spec"]
budget = plan["budget"] | {"starts": 1, "max_evaluations": 500}
fixed = check.study.cache.checkpoint(
    root / "controls", "first-only", check.content_hash([plan["artifact_sha256"], budget]),
    partial(check.study._compute, spec, contract, train, budget),
)
assert fixed["fit"]["parameters"] == original["fit"]["parameters"]
assert fixed["attempts"] == original["attempts"]
CONTROL
review="$PWD/$r/eval-runtime"
mkdir -p "$review/scripts"
git archive 315b38a0 src scripts configs/target_eval/phase_b_v2/specs configs/mechanism_eval/phase_b_v1/specs configs/mechanism_functional_v1.json | tar -xf - -C "$review"
cp "$pack"/scripts/{run_response_rehearsal,response_trials,forecast_decision,forecast_domain,score_response_rehearsal,report_response_rehearsal}.py "$review/scripts/"
export PYTHONPATH="$review/src:$review"
python -P -m scripts.score_response_rehearsal --root "$r" "${reuse[@]}"
python -P -m scripts.report_response_rehearsal --root "$r"
```

[Training decisions](../output/response-rehearsal-20261217/locked.json) · [Panel scores](../output/response-rehearsal-20261217/assessment.json) · [Restricted models](../output/response-rehearsal-20261217/diagnostics/t2-easy.json) · [Rejected fit replays](../output/response-rehearsal-20261217/diagnostics/resolution-traces/summary.json) · [Seed sensitivity](../output/response-starts-20261217/summary.json)
