# Choosing arguments before fitting

Open `REPORT.html` in a browser. It works offline. Use the example buttons
to see exact recovery, a close approximation and a failed argument choice.
The benchmarks section uses training events only. Selecting a request or
an event in the report changes only the display.

## Files

| File | Contents |
| --- | --- |
| `PHASE_C_SHAPE_ARGUMENTS_*.md` | Protocol, supplementary controls, transfer procedure and results when included |
| `equations.csv` | Forecast NMSE per synthetic law, averaged over requests |
| `events.csv` | Per-schedule scores, method and array key for each request |
| `forecasts.npz` | Double-precision time, inputs, observations and predictions on the new schedules |
| `models.json` | Formulas, coefficient vectors, operation suggestions, pre-fit menus, selected models, scores and curve keys |
| `rankings.json` | Pre-fit scores for the argument templates of each operation |
| `summary.json` | Aggregate results, paired intervals, eligibility, diagnostics and costs |
| `precision.json` | Numerical replay of the primary and prespecified control arms |
| `competition.json` | Exploratory reuse of fitting slots, including shuffled controls |
| `sensitivity.json` | Four-driver stress test with the correct operation supplied |
| `units.json` | Changed-unit replay of the observed operation packets |
| `training.json` | Separate benchmark training curves, formulas, coefficient vectors and eligibility |
| `synthetic-training.json` | Synthetic training events, scaling, driver order and decay for each case |
| `packet-schema.json` | Input schema for the standalone argument selector |
| `example.json`, `example-arguments.json` | Standalone input and expected output for equation 019, third request |
| `MANIFEST.sha256` | SHA-256 digest of every other file |

## Reproduce one choice

In the project environment, run the following command with the correct
path to the extracted example. No external provider is needed.

```sh
python -m scripts.shape_arguments.nominate /path/to/example.json output/argument-example
```

The printed result should match `example-arguments.json`. The sealed
`arguments.json` in the output directory also has provenance. Use a different
directory if changing the packet. To reproduce another synthetic request,
take the corresponding object in `synthetic-training.json` and add the three
operation strings from its entry in `models.json` as the fields `first`,
`second`, `third` of `operations`. Two interrupted requests have no strings.

## Read a curve

Run this in the extracted folder. Indices are zero-based. One request
produces several matched decisions. The three shuffled controls have
separate curves. The overview averages those controls within each equation.

```python
import json
from pathlib import Path
import numpy as np

case, draw, method = "case-019", "2", "lm_shape"
item = json.loads(Path("models.json").read_text())[case]
key = item["links"][draw][method]
with np.load("forecasts.npz", allow_pickle=False) as archive:
    observed = archive[case + "_observed"]
    predicted = archive[case + "_" + key]
    time = archive[case + "_time"]
    u, v = archive[case + "_u"], archive[case + "_v"]
loss = np.mean(((observed[:, 1:] - predicted[:, 1:]) / item["scale"]) ** 2)
print(loss, item["draws"][draw]["scores"][method]["nmse"])
```

The model has an intercept, two raw input gains, decay 0.45 and up to
three additional terms. Each term stores the two input names, their scales,
a checked formula, local coefficient values in A, B, C order for the names
present, and an optional center. Apply each scale to the corresponding tanh
coordinate. Subtract the center before applying the outer gain. The
`beta` vector stores the intercept, the two raw gains in u, v order, then
the outer gains in term order. For equation 019 the fitted intercept in
storage includes a centering adjustment.

The interactive charts use 32-bit display coordinates. Quantitative scores
and archived series retain double precision. Treat all proposed expressions
as data. Use the project's restricted reader for mathematical operations.
The archive excludes provider credentials, hidden reasoning and raw receipts.
