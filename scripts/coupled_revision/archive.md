# Coupled equation revision · training study

This archive contains the 28 automatic parents, three revisions of each,
all input schedules and measured training events. See `variants.csv` for
the identifier of each presentation. The study evaluates each revision
on the same training events that informed it. It contains no official
validation or test measurements.

| File | Contents |
|---|---|
| `summary.json` | All aggregate results, denominator definitions, paired changes, protection checks, computational cost, hashes and controls |
| `variants.csv` | Mean training error per presentation and arm, with the identifier for numerically identical panels |
| `targets.csv`, `events.csv` | Scores per measured output and per training event and output |
| `edits.csv`, `slots.csv` | Retained changes, placements, and every charged fitting attempt including unsuccessful proposals |
| `contrasts.csv` | Extreme differences and errors across matched intervention schedules. Other supplied histories sometimes change too. |
| `sensitivity.csv` | After selection, exchange the driver schedule only. Repeat with each of the two auxiliary histories held fixed. |
| `flags.csv` | Absolute errors in physical units at points originally flagged as repeated problems |
| `effort.csv` | The separate study restricting expensive objective evaluations |
| `vNN/parent.json`, `vNN/A.json`, `vNN/B.json`, `vNN/C.json` | Portable model records and their hashes |
| `vNN/schedules.json` | Chronological times, initial observations, supplied signals and covariates, without later target measurements |
| `vNN/evidence.json` | Observations, rollouts, ordered parameters, ports, normalized axes, edits and warnings |
| `index.json` | Identifiers and content checksums |

The parent was selected in the earlier training rehearsal. A refitted
coefficients. B added at most two terms selected from a mathematical
library. C let GPT-OSS-20B operations compete for the same final fitting
slots under a training-based trigger. Fitting allowed earlier coefficients
to change in all arms. Both edits at a single site act together.

## Replay

Use the autoformalism checkout from this study with its scientific Python
environment active. Run from the repository root. This reads this project's
verified archive in place and requires no provider, ACES, training folders
or prior experiment outputs.

~~~sh
export PYTHONPATH=src:.
python -m scripts.coupled_revision.package verify coupled-revision.zip --workers 4
python -m scripts.coupled_revision.package verify coupled-revision.zip --case v01 --arm C
~~~

To issue predictions with a chosen arm, supply a JSON array with the same
schema as the appropriate schedules file. Each request contains only time,
initial target readings, inputs, supplied auxiliaries and covariates. This
command reads only the index and the selected model from the archive.
It records every attempted event in order, including numerical failures
and warnings about sampled target values. It never fits or switches models.
Use a new output directory when changing requests or policy.

~~~sh
python -m scripts.coupled_revision.package forecast coupled-revision.zip \
    --case v01 --arm C --requests schedules.json --out issued
~~~

For a single numerical model, the forecasting interface is also available
in Python. The input keys and their roles must match the model layout.

~~~python
import json
from zipfile import ZipFile
from scripts.coupled_revision.replay import predict

with ZipFile("coupled-revision.zip") as z:
    model = json.loads(z.read("v01/C.json"))
    events = json.loads(z.read("v01/schedules.json"))
predicted = predict(model, events)
~~~

## Reading the equations

The `parent` object records the original kernel. The actual fitted
parameters are in `model.point` in the order in `evidence.parameters`,
followed by one scalar amplitude per retained term in `model.terms`.
The portable record uses numerical graph coordinates, which may already
be centered, scaled or oriented. The parent equation text alone does
not define a revised model. Always use `predict` with the whole record.

For each term, transform each active coordinate by
`tanh((level - center) / width)`. Evaluate the argument template at the
listed settings. Apply the operation to this argument and subtract its
value at zero. Multiply by the fitted gain. Sum changes at the same site.
For a rate or algebraic site add that sum to its expression. For a speed
or shared coefficient multiply by `1 + 0.95*tanh(sum / 0.95)`. The solver
propagates those changes through the coupled equations at every substep.
A spreadsheet-safe leading apostrophe on a text field in a CSV is for
display only. JSON retains the original strings.

NMSE uses squared residuals after the first sample, divided by the
observed variance of that target pooled across the training samples.
Average over targets, then events and then variants. Lower is better.
A practical difference must exceed both 0.0001 and 5% of the smaller
error. This reporting convention has no significance-test interpretation.

## What changing only the driver means

For each contrast, both events share the measured start, time, covariates
and all other external inputs. The two events can have different auxiliary
histories. The names `off` and `on` identify the reference and comparison
event. The driver can be active in both.

At the observed extreme, `driver_at_off` holds the reference auxiliaries
fixed and changes the driver. `driver_at_on` uses the other auxiliaries.
Similarly `aux_at_off` and `aux_at_on` change auxiliaries while keeping
the driver fixed. The total forecast difference is `driver_at_off + aux_at_on`
or equivalently `driver_at_on + aux_at_off`. The two driver effects can
differ by an interaction. The RMS columns measure the response over the
whole interval starting at the first input difference. An empty result
with an unresolved reason means a mixed rollout failed a numerical or
domain check. The mixed histories may be physically unrealistic. They
measure the model's input sensitivity only. They never enter selection.
