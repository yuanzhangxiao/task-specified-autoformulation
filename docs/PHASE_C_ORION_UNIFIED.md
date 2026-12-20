# Numerical exports for the combined construction rehearsal

## Integration contract

Use `from scripts.orion_unified import api`. The caller restores the three
training-only roots with `scripts.graph_choice.policy.restore(selection, panel, compact)`.

- `api.identity() -> dict` binds the implementation and upstream methods.
- `api.export(bundle, method: str) -> dict` takes an actual attempt name, such
  as `original`, `cycle`, `compact`, `protected_response`, `protected_revision`,
  `joint_revision`, `balance`, `feedback`, `oscillator`, `refined_checkpoint`,
  `saved_fit`, `additional_fit`, `response_reference` or `persistence`.
  Unavailable or unsupported methods raise `ValueError`. The record includes
  `method`, `layout`, `domains`, `model`, `equations`, `parameters`, `initials`,
  `dependencies`, `graph_scope`, `limitations` and `artifact_sha256`.
- `api.predict(record, requests: list[dict]) -> list[dict[str, list[float]]]`
  replays a single method independently per request. It expects
  `integrated_forecast.inputs` records. A failed numerical or explicit
  target-domain check raises `ValueError` and never switches models.
- `api.graph(record) -> dict[str, list[str]]` returns **destination to direct
  sources** including dynamic self-dependence. Public names are unchanged.
  Internal symbols use reserved names beginning with `@`. Initial-value
  dependence is separate in `initials`. `graph_scope` is `structural` for
  explicit dependencies, `conservative` where inactive or cancelled paths
  may remain, or `limited` where direct paths are incomplete. Do not infer
  a missing scientific mechanism from an incomplete graph. No scope proves
  net response, scientific validity, identifiability or fit convergence.

Records carry fitted numerical payloads and remain replayable without training
folders under the same implementation. They confer no new scientific decision.

## Calling the export

```python
import json

from scripts.graph_choice import policy
from scripts.orion_unified import api

bundle = policy.restore(selection, panel, compact)
attempt = policy.one(bundle, request)["methods"]["selected"]
record = api.export(bundle, attempt)
copy = json.loads(json.dumps(record, allow_nan=False))
dependencies = api.graph(copy)
curve = api.predict(copy, [request])[0]
```

For a frozen method, export once and pass all input schedules to that same
record. Only use `policy.one` when reproducing the upstream routing decision.
The exporter does no search, refitting, interpolation changes or fallback.
The request contains only `time`, `inputs`, `auxiliaries`, `covariates` and
`initial`. Batches preserve order, and any failure rejects that call.
Use singleton calls to keep a separate rejection record for each request.

- The integrated equation routes keep the restricted formula, initializers,
  fitted coefficients and solver settings. The fitted coefficients supersede
  the proposer starts. Algebraic targets are recomputed even at the first
  sample. Recovered fits use the existing numerical grid refinement. A
  protected revision also replays the parent and requires exact preservation
  of all other outputs.
- Pulse responses use physical rates. A protected response adds the fitted
  increment to an independently propagated neutral trajectory. Its graph
  separates the two sets of internal states. Conditional balance models keep
  the ordered forcing and auxiliary ports. Signed feedback models expose
  the actual orientation, scaled coordinates and feedback equations.
- Reference filters use `@start` constants for initial measurements. They
  cannot feed later observed samples back into the prediction. The persistence
  baseline has zero derivatives. The upstream `midpoint` and `support_blend`
  diagnostics combine forecasts after routing. They never enter the method
  order and have no single fitted graph, so `export` declines them.
- For `original`, the protected and signed engines expose their fitted
  restricted formulas. Controlled-language packets use the original reviewed
  `portable`, `continuous` or `bounded` choice. Only the primary issued
  alternative determines the graph and curve. The original receipt and
  warnings remain intact. A bounded recovery must still have a warning
  route and its separate minimax receipt. No prompt is reinterpreted.
- The fixed-basis and bounded graphs retain shared modes, remove zero
  weights and separate dependencies on frozen source starts. The continuous
  graph substitutes fitted gains, rates and shape parameters into the
  original derivative function. The extracted edges must be present in
  the original operator graph. The displayed equations round coefficients.
  Use the full-precision parameters and the saved input interpolation
  rule for numerical work. The mapping in `equations.symbols` links internal
  state names in these displays to the corresponding `@` names.
- An explicit positive or nonnegative domain is checked literally on the
  reported grid. An absent domain is marked `unassessed`. The wrapper
  neither guesses a sign nor clips a curve. Passing on samples cannot
  certify the trajectory between samples or on new schedules.

The numerical payload in `model` is authoritative. Equation text is for
inspection only. The content digest detects changes to a record during
storage or transfer. It does not authenticate an untrusted party that can
also replace the digest. Start from `policy.restore` and retain the trusted
receipt separately. Record and check `api.identity()` at experiment start
and end. The API caches the loaded implementation digest within a process.
Changing source files or numerical package versions calls for a fresh process
and a new receipt. Retain the outer review and support warnings separately.
A portable curve carries no upgrade to the parent scientific assessment.

## Archived training replay

The audit used the December 20 training archive. It verified the choice and
issuance manifests, restored the fitting history for each `full` subset,
reconstructed the public request hashes, serialized every available single
method to strict JSON and replayed it against the archived attempts. It used
no omitted-event scores or official validation or test data.

| Method | Exports | Exact event replays | Rejections | Selected events |
|---|---:|---:|---:|---:|
| original | 17 | 252 | 0 | 204 |
| compact | 4 | 64 | 0 | 64 |
| balance | 4 | 64 | 0 | 32 |
| cycle | 2 | 32 | 0 | 32 |
| refined_checkpoint | 2 | 32 | 0 | 32 |
| saved_fit | 3 | 48 | 0 | 32 |
| additional_fit | 2 | 12 | 0 | 12 |
| protected_response | 3 | 48 | 0 | 0 |
| protected_revision | 3 | 48 | 0 | 0 |
| joint_revision | 3 | 48 | 0 | 0 |
| feedback | 2 | 32 | 0 | 0 |
| oscillator | 2 | 32 | 0 | 0 |
| response_reference | 28 | 390 | 18 | 0 |
| persistence | 28 | 408 | 0 | 0 |
| **Total** | **103** | **1,510** | **18** | **408** |

All 408 selected forecasts across 28 variants matched at every target and
sample, with no tolerance. The 18 rejected reference attempts carried
nonnegativity warnings in the archive. This checks implementation fidelity,
not predictive quality. The event counts include multiple methods per
event and can include equivalent designs across variants. Of the 103 graphs,
66 have structural scope and 37 conservative scope. The parallel pulse
variant was checked synthetically only.

Run from the project root with the matching environment. Repeat with the same
output directory to reauthenticate the archive and resume verified packets.
A fresh output directory forces independent replay.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
.venv/bin/python -m scripts.orion_unified.audit \
  --archive output/automatic-construction-20261220 \
  --root output/orion-unified-training-replay --workers 2
.venv/bin/python -m pytest -q tests/test_orion_unified*.py
```

The API identity digest for integration is
`e1fbd1ae5639ca3e4e778835fcd47522e53f318a764dc596ab1c08bab068f493`.

The full archive check and its resumed run produced the same `summary.json`
artifact digest `b68b67ba1af6bda642f4765473dde1c20cb952a4208b5859eb855273455c5b4c`.
A separate synthetic smoke check used `policy.train` and `policy.restore`
on three independent fixtures. All 13 serialized predictions matched
`policy.one` for the original route. Six used the fixed basis, four used
continuous fitting and three used bounded recovery with its warning.
These synthetic events are separate from the 408 archived requests.

## Scope for scientific review

For direct edges, distinguish a sampled input `x` from a frozen
`@start:x` node. The latter has no live incoming edges. Its initializer
`initial[x]` denotes the public value at the first sample of that input,
auxiliary, target or scalar covariate. An evidence checker that cannot
bind this constant should return unresolved initial support. It must not
count a constant as a mediated dynamic path. In fixed-basis models the
reported target is an algebraic sum anchored at its measured start.
Feedback through a measured target is distinct from transmission through
an unobserved state. Use the frozen review for its own scientific
judgments and the exported graph for inspection.
