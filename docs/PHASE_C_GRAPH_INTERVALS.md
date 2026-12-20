# Using an interval of constant input in a longer experiment

20 December 2026 · Optional change to the public graph constructor

A command can change, return to rest and reveal several cycles of the
observed variable before the next change. Rejecting the oscillator hypothesis
solely because that command was nonconstant over the *entire* experiment is
unnecessarily restrictive. The [input grouping study](PHASE_C_COMMAND_EXTRAPOLATION.md)
exposed this case. This is a development change motivated by a known omission.

## General rule

1. Fit and retain the [primary public construction](PHASE_C_SHARED_GRAPH_CHOICE.md)
   without changing any decision or earlier scientific review. Keep the
   earlier result unless the public roles support the signed feedback family,
   the previous oscillator test stopped specifically for lack of a whole
   steady input, the ordinary feedback graph was admitted and no challenger
   was available.
2. Split every fitting schedule into maximal runs of exactly equal input
   samples, under the declared continuous linear interpolation. Use the same
   orientation and pooled fitting scales as before. Within each run of
   at least five samples, count alternating interior extrema with prominence
   at least 0.25 output SD. If at least three appear together in one run,
   admit the **hypothesis** of self-excitation. A decaying transient could
   produce this evidence too. The rule is for proposing a graph. It gives
   no scientific approval.
3. Refit the two existing alternatives to every original training sample,
   starting at the original event start, with all earlier driving history.
   Never reset an unobserved state at an interval boundary. Optimizer
   starts, constraints, evaluations, active-path checks and mesh checks are
   unchanged. Choose one complete model by the same sum of level error,
   sensitivity to scaling and sustained-input penalty. Fall back to the
   earlier numerical answer on failure. Failed fits remain in the receipt.
4. Lock the decision. A new command cannot affect it. Export numerical
   predictions, the earlier choice, other executable alternatives, and
   a separate unresolved assessment for the new scientific hypotheses.

This uses no thresholds in physical time, no domain or channel identities,
no handpicked input levels and no requested peak count. It is limited to
the supported public contract and exact held inputs. For a noisy input,
a numerical equality rule need not reveal a useful interval.

## Running from one public directory

The only training inputs are `proposer_prompt.txt` and `train.json`.
Use a fresh run directory for a new dataset. The request file is a JSON
list with `time`, `initial`, `inputs`, `auxiliaries` and `covariates`
for each requested event. Use empty maps for absent roles. Post-start
measurements are forbidden.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.graph_choice fit --include-intervals --root "$RUN" "$PUBLIC"
python -m scripts.graph_choice predict --root "$RUN" --out "$OUTPUT" "$REQUESTS"
```

The first command can be repeated after interruption. A missing or
conflicting add-on receipt stops prediction. Use the **same option** when
resuming. Omit the option for the unmodified primary study. [Comparing
omitted training commands](PHASE_C_GRAPH_COMMAND_SELECTION.md) is a
separate option that includes the interval rule. Keep that extra comparison
off in the interval-only experiment.

## Coverage and verification

Replaying eligibility on the 28 original packets, each with a full fit and
four omissions, found no additional eligible case among 140 decisions.
Ten already admitted a loop on the original rule. Under the different
command split, two of 32 decisions used interval evidence, both on the
same underlying numerical data. The remaining 30 choices were ineligible
for this change. In the [transfer experiment](PHASE_C_GRAPH_TRANSFER.md)
zero of six original fits required the change.

On a fresh 12-event fitting directory from the grouped split, the CLI
computed risks .1102383 and .0617133, selecting the lagged inhibitor.
All four predictions for **each** alternative exactly matched the separately
run grouped study. All four selected forecasts improved, from mean NMSE
1.11450 to .05160. Repeating both public commands reproduced the same
decision and forecast records. On the distinct two-output response
experiment, both the earlier choices and all prediction attempts matched
the primary study exactly.

| Verification record | SHA-256 |
|---|---|
| Interval decision | `9d4897773c45fdeef69acbc67865c41a9db6634b9d80123262ed44e56ef9e08d` |
| Four requests | `2667149cf18c06c70eb8d68aeb90c3a324aae5e8682f40b7c730fa9d912a092f` |
| Two-output response requests | `0d9b1c29d9ecb99842352df82f7b94a64c637a24970098554ef6d780b2c868b6` |
