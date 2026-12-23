# How to run a formal task

The [trial definition](PHASE_C_FORMAL_TASKS.md) and
[versioned inputs](../configs/phase_c_formal_tasks_v1.json) specify the main
condition. The experiment needs a declared scientific meaning before fitting.
In this rehearsal the project catalog records an interpretation of
each public document. It is a reference condition for future experiments on
interpretation errors. The language-model interpreter is outside this run.

Use the [position-based compiler](PHASE_C_FORMAL_COORDINATES.md) for the
main condition. It gives the numerical code the ordered channel definitions
and opaque symbols. The original names are restored for inspection and
public forecasts. The original spelling-sensitive run is retained as a
diagnostic and never supplies a candidate for the main run.

## What enters the search

Each task has an inventory of channels, an initialization rule, and scientific
requirements. Each training event contains a monotonically increasing time
array, full trajectories of the measured targets, any supplied external and
auxiliary signals and any fixed quantities. A continuous input uses the knots
of its own event. All training events for a given presentation share one fit.
At replay the request contains only the time array, external and auxiliary
signals, fixed quantities and initial target observations. Later target
values are absent.

The compiler checks the document digest and line references, channel roles,
allowed associations, and agreement between construction and scoring. The
digest associates text with declared information. It does not choose a
solver. The numerical interface gets the typed task and rows. Scientific
statements belong in the task. Mathematical realizations belong in the search.
For example, a command with no stated recipient generates a disjunction over
targets. Selecting one recipient in advance would give the algorithm extra
information.

The following boundaries apply to version 1.

| Requirement | What the search knows | Limits |
|---|---|---|
| Influence, memory, explicit delay | Source, target and kind of path | The destination must be a target. The source may be a command, an auxiliary or another target. Memory can be in the output. A specified delay needs another dynamic state. |
| Delayed regulation of loss | Stock, regulator, possible baseline and observed loss if supplied | At most one regulated loss. Additive composition is a working assumption. |
| Transport, internal source and exchange | Roles may be bound or left open | The bound solver expects three distinct input roles. Unassigned roles go through graph search. |
| Persistent nonlinear feedback | Source and observed endpoint | The present implementation accepts one command and one output with common hidden preparation. |
| Storage with a threshold outlet | Inflow, geometry and, for a connected store, its upstream start and geometry | The storage solver supports one local store with at most one upstream transfer. |
| Observation error | No distribution specified | The main condition has no calibrated probability for a mechanism. |

The validator rejects unsupported combinations. In particular, free assignment
of roles cannot certify a sign constraint. The graph projection checks necessary
conditions. Full signs, scientific meanings, signal attribution and stability
outside simulated schedules cannot be certified from reachability.

## All 28 presentations

The [training results](PHASE_C_FORMAL_TASK_RESULTS.md) use the project
catalog. Start in the checkout with its scientific Python environment.
The following block copies only the two permitted files for each variant.
Choose a new `WORK` directory for a new experiment. An unchanged repeat
compares the files before resuming.

```bash
set -e
export PYTHONPATH=src:. PYTHONHASHSEED=0 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
WORK=output/formal-suite-reproduction
SOURCE=artifacts/phase-c-development-final-v2/public
PUBLIC="$WORK/inputs"
CATALOG=configs/phase_c_formal_tasks_v1.json
OUTPUT="$WORK/main"
CONTROL="$WORK/control"
for packet in "$SOURCE"/*; do
    folder="$PUBLIC/$(basename "$packet")"
    mkdir -p "$folder"
    for file in proposer_prompt.txt train.json; do
        if test -e "$folder/$file"; then
            cmp "$packet/$file" "$folder/$file"
        else
            cp "$packet/$file" "$folder/$file"
        fi
    done
done
python -m scripts.formal_tasks.positions \
    --public "$PUBLIC" --catalog "$CATALOG" --root "$OUTPUT"
python -u -m scripts.protected_rehearsal.connected \
    --root "$OUTPUT/run" --public "$OUTPUT/compiled" --workers 6
```

Continue with [verification and export](#check-the-exported-predictions)
below. The optional earlier comparison in our report used
`--prior output/connected-rehearsal-20261222`. The primary training scores
and intervention decisions are reproducible without the earlier run.
The following voltage example is a separate experiment with its own paths.

## A new example

The [example generator](../scripts/formal_tasks/example.py) supplies a small
voltage experiment outside the catalog. Its document says that an input
`u` drives a measured voltage `y` through a dynamical response with common
preparation. The experimenter supplies a `memory` requirement. The simulator
and its coefficients stay outside the public packet. The constructor receives
neither the hidden dimension nor the equation. This is a check of the interface
under a supported predicate. Its four simple trajectories are too limited to
test scientific generality.

Run from the repository root in the same numerical environment as the study.
Use fresh locations below for an independent fit. Repeating commands in
identical locations checks and resumes the existing run.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
WORK=output/formal-position-example
python -m scripts.formal_tasks.example --out "$WORK/source"
PUBLIC="$WORK/source/inputs"
CATALOG="$WORK/source/example.json"
OUTPUT="$WORK/main"
CONTROL="$WORK/control"
python -m scripts.formal_tasks.positions \
  --public "$PUBLIC" --catalog "$CATALOG" --root "$OUTPUT"
python -u -m scripts.protected_rehearsal.connected \
  --root "$OUTPUT/run" --public "$OUTPUT/compiled" --workers 1
```

For a new dataset, supply one folder per variant containing exactly
`proposer_prompt.txt` and `train.json`. The JSON file has `name` equal to
`train` and a `rows` array. The example shows the exact event fields. Provide
a separate catalog with version 1, the shared policy and the readings.
Each reading binds at least one document by its SHA-256 digest using UTF-8
and normalized newlines. Include nonempty line references for signals,
inventory, initialization and requirements, the interpretation note and
the three task fields. Review the list of mathematical assumptions in
`review.json` before starting the search. The compiler checks line references
and names. It cannot decide if prose was interpreted correctly.

## Check the exported predictions

The main study used the same steps with the experiment catalog and six
construction workers. In the first command below, the optional argument
`--prior` may point to a preceding training rehearsal with subdirectories
`inputs` and `connected`. Supply it on first assessment or leave it out for
all repeats. The comparison requires identical training rows and normalization.
It is applied after commitment. Neither the comparison outputs nor these
checks can select a model.

```bash
python -m scripts.formal_tasks.assess --root "$OUTPUT" --workers 1
python -m scripts.formal_tasks.commands --root "$OUTPUT" --workers 1
python -m scripts.formal_tasks.invariance prepare --root "$OUTPUT" --control "$CONTROL"
python -u -m scripts.protected_rehearsal.connected \
  --root "$CONTROL/run" --public "$CONTROL/compiled" --workers 1
python -m scripts.formal_tasks.invariance compare --root "$OUTPUT" --control "$CONTROL"
python -m scripts.formal_tasks.report \
  --root "$OUTPUT" --public "$PUBLIC" --out "$WORK/review"
```

1. The connected run replays the exported models one event at a time in
   reverse order. The assessment independently loads that archive and replays
   every event in forward order. Both require the same predictions and no
   numerical fallback. Each event and output must reproduce its committed
   NMSE within `1e-10`. This checks the same executable in two orders.
2. An observed paired response compares events that differ in one command
   at equal observed starts with the same grid, other commands and fixed
   quantities. The auxiliary histories may change later. For each input and
   target, choose the pair with greatest measured response RMS. Repeat the
   predicted difference while holding the auxiliary histories of one event
   fixed, then repeat using those of the other. Report the differences at the
   largest observed effect. The two additional values have no observed labels.
3. A second diagnostic works without matched outputs. For each command,
   find the two schedules with the largest mean squared difference among
   those with the same clock and initial command. Break ties by training row
   order. Replace only that command in each of the two original contexts.
   Report the maximum absolute change per output in training standard
   deviations. Compare it with the sum of the two observed integration grid
   discrepancies. This is a sensitivity diagnostic. It gives neither a
   rigorous integration error bound nor a causal identification test.
4. A separate fit replaces every channel name, document identity and task
   folder. Reverse alphabetical and dictionary order. Preserve declaration
   order, roles and numerical data. Compare the resulting mathematical
   inputs byte for byte, then refit in an independent directory. Compare
   the initial models, decisions, errors, trajectories and prediction
   records exactly. These diagnostics test sensitivity to spelling. They leave
   sensitivity to channel order, role semantics and family coverage open.
5. The standalone `REPORT.html` shows initial and final models, observations
   and errors, outcome changes, fitted equations, feature tolerances, command
   probes, formal tasks and source documents. Expand the revision history
   of a targeted model to inspect the saved optimizer steps. The same
   comparisons appear in `repair-checks.csv` inside the archive. Group by
   variant and attempt when counting fits. Each fit can have several steps.
   `REVIEW.zip` includes numerical
   models, training requests, full curves, tables, model identifiers and a
   replay command. Check `checksums.txt` after transfer. Keep the numerical
   environment and source version in the sealed plans.

The algorithm and budget for initial generation are described in
[the training protocol](PHASE_C_FULL_TRAINING_REHEARSAL.md). The
[combined revision policy](PHASE_C_JOINT_RESPONSE_PLAN.md) has a separate
upper bound of 20 fitting attempts per eligible variant. These comprise up
to eight coefficient refits, six equation expansions, two targeted refits
and four graph changes. A successful targeted refit ends the intervention
search. If graph search is needed, it evaluates the full shortlist and
chooses the simplest qualifying repair in the error band. Each attempt
permits at most 36 optimizer evaluations and three checkpoint audits. The initial
construction, sensitivities, integration checks and diagnostics are separate
work. The optional additional pass for remaining feature misses is disabled.

## Reuse the model in the original notation

The report folder contains a self-contained `REPORT.html`, the reviewed
tasks in `TASKS.md`, a variant table, the scores and `REVIEW.zip`.
The README inside that archive includes two executable examples using
the same model and schedule. The first uses the numerical symbols.
The second uses the public ones. For another task in the same packet, use
its `numerical_packet` and `binding` values from `tasks.json` as `TAG`
and `DIGEST` respectively. After extracting the review bundle and its
model archive as in the README, replay with

```bash
python -m scripts.formal_tasks.forecast \
  --model "$PACKET/models/$TAG" \
  --binding "$PACKET/bindings/$TAG.json" --expected "$DIGEST" \
  --requests "$PACKET/public-requests/$TAG.json" --out "$PACKET/$TAG.json"
```

The binding pairs an ordered declaration with a specific model. The public
adapter validates input roles, relabels only the channels and calls the same
sealed forecast routine. The output contains every predicted target and
a fallback flag. For the issued schedules, the value of `numerical_receipts`
must equal the variant's `digest` in `provenance/verified.json`.

To reproduce the older diagnostic use separate output directories. Run
`scripts.formal_tasks.prepare` in place of `positions`. Its independent
control uses `scripts.formal_tasks.neutral --root "$OUTPUT" --out "$CONTROL"`
and, after the second connected run,
`scripts.formal_tasks.sensitivity --root "$OUTPUT" --neutral "$CONTROL"`.
That control preserves the alphabetic order of public names relative to
each other. Their order relative to generated states can still change.
