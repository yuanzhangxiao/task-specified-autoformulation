# Where formal support and missing input evidence coexist

31 December 2026 · reporting addition after scoring

The selection experiment is sealed. This is a **training-only display**
of two separate properties of the existing primary model. No grades,
routes, forecasts or decisions change. It should help a researcher
decide which requirement or input path to inspect next.

Report the inherited formal support verbatim. Separately report the
existing [history bound](PHASE_C_ROBUST_TRANSFER_DIAGNOSTICS.md) for
the final graph, even after the last optimization slot. Repeat the
original materiality rule on each input-specific bound. A positive
bound greater than both 0.0001 and 5% of that fit's training NMSE
is a material input conflict. Give the input, output, example,
time, observed difference and error bound. Do not add overlapping
one-input bounds. Keep smaller discrepancies and a large aggregate
bound without a large one-input bound visible. A positive aggregate
does not by itself identify an input. Nominally exact but very small
differences can be numerical. Absence of a match conveys no guarantee.
The historical trigger is an engineering rule, not a noise test.

Use only the existing sealed training profiles for the four primary
model policies and the exact same arithmetic on an individual sealed
deployment. A standalone model with no applicable differential graph
must remain unassessed. Keep its report distinct from the scientific
credit of any individual forecast. In particular, support attached
to an equation never transfers to a backup.

These diagnostics were motivated by the already observed remaining
conflicts. Retain the complete study roster. Any accounting of their
contribution to previously scored errors is descriptive and downstream,
with no role in the training calculation or the choice of models.

## Individual use

Use the [same environment and public packet](PHASE_C_ROBUST_TRANSFER_REPLAY.md).
After the standalone combined fit, set `CHECK` to a fresh output folder
separate from the model and input directories. No request schedules
are needed. Use the deployment digest saved independently of the model.

```bash
"$PY" -m scripts.robust_transfer.pathways model "$PACKET" "$Y" "$DEPLOY_PIN" "$CHECK"
"$PY" -m scripts.robust_transfer.pathways model "$PACKET" "$Y" "$DEPLOY_PIN" "$CHECK" --verify
```

Inspect `summary.formal_support` and `summary.status` in the return
value. The complete record is in `CHECK/pathways.json`. The examples
include the supplied signal spellings, the number of matched pairs
and the two training row indices at the largest separation, indexed
from zero. For example, an equal forecast at the two times in one
pair must have an absolute error on at least one trace of at least
half their observed gap. `boundary` is the separate proof status of a
sufficient domain condition. An unresolved sign test is inconclusive.

| History status | Interpretation |
| --- | --- |
| `material_input_conflict` | At least one isolated missing input has a bound exceeding the search threshold. Inspect the indicated dependency. |
| `material_floor_without_single_driver` | The full floor exceeds the threshold, but no individual driver clears it in isolation. More than one dependency or a better intervention design may be needed. |
| `below_or_at_threshold` | There is a positive discrepancy, possibly as small as roundoff. No individual driver exceeds the threshold. |
| `no_conflict_detected` | The bound is zero. The diagnostics can miss absent effects when no comparable histories are available. |
| `unassessed` | The primary is absent or outside this differential graph audit. |

On a study use its verified training profiles and a separate folder
per panel. The source code reads the training profile alone. No
individual forecast or reference trajectory is required.

```bash
"$PY" -m scripts.robust_transfer.pathways panel "$Y" "$PROFILES" "$CHECK"
"$PY" -m scripts.robust_transfer.pathways panel "$Y" "$PROFILES" "$CHECK" --verify
```

## What remained after simplification

Each row covers 144 fits. The first two panels are retrospective.
Compact and combined share their primary fit. The last column counts
positive whole-graph floors at or below the threshold. No panel had
a material aggregate without a material isolated witness, and all
primary models were applicable. The audit was replayed separately
after the results had been scored.

| Panel | Routed conflicts | Compact conflicts | Distinct systems with a compact conflict | Of the compact conflicts, formally supported | Smaller positive floors after compact |
| --- | ---: | ---: | ---: | ---: | ---: |
| Earlier 1 | 9 | 9 | 3 | 9 | 15 |
| Earlier 2 | 8 | 7 | 3 | 6 | 18 |
| Fresh | 10 | 9 | 3 | 9 | 9 |

On the fresh panel all ten flagged routed fits triggered an attempted
direct dependency. These were the results on the **training events**.
For each row, the direct trial is the common first attempt in both
policies. The other two opportunities kept the larger graph in direct
and tried smaller graphs in compact. The old parameters and public
requirements were retained as commitments.

| System | Flagged runs | Training NMSE before | Floor | Largest gap, training SD | Direct trial NMSE | Outcome in compact |
| --- | ---: | ---: | ---: | ---: | ---: | --- |
| s03 | 3 | 0.271626 | 0.111726 | 2.167 | 0.271285 | Gain below 5% |
| s11 | 1 | 0.020299 | 0.004003 | 0.673 | 0.013699 | New link accepted |
| s34 | 3 | 0.348463 | 0.168031 | 3.676 | 0.348268 | Gain below 5% |
| s45 | 3 | 0.225604 | 0.072428 | 2.089 | Unqualified | Two meshes disagreed |

For s34, training rows 5 and 6 have observed values 0.19369 and
0.72954 at time 9.75. The missing driver explains a structural floor
of 48.2% of incumbent training loss. The plain additive link reduced
training NMSE by only 0.056%. An empirical need to access a signal
does not specify a useful function, sign or location for a connection.
For s45 the mesh issue occurred during fitting. It is independent of
the mesh failures at forecast time. No candidate displaced the
incumbent solely because a missing input was detected.

In a separate join to the already scored combined forecasts, these
three unresolved systems accounted for 36 of 576 forecasts and
24.1% of remaining loss. All 36 were primary rollouts. A rescue
triggered only by solver failure would leave every one unchanged.
This is a descriptive accounting on known results. It is not evidence
that all of that error is recoverable by adding a path.

Verified reporting artifact digests in the same order as the panel table

```text
0ec0f180a0772980172fa657fb7553b472b5b0e476e306e91c4570fbea8610ae
948f6fe490022511b12ccb6f607a201e5ca9034b236e359f7a3c4d60967da60a
9d2521579707988634b856b5fcb771cb36440f76ee5b14258bf4b0aaa1cee745
```
