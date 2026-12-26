# Ordered export of construction and revision forecasts

26 December 2026 · [Original pilot](PHASE_C_NINE_SYSTEM_TRANSFER.md) · [Matched revision plan](PHASE_C_FEEDBACK_PATHS_PLAN.md)

## Why this control is separate

The constructor froze a list of fitted methods. For each schedule it took the first method that produced a valid curve, recording the attempts. The earlier parent assembler instead replayed the first method alone over the fitting population. That step stopped when even one curve required a fallback. The earlier report and its missing forecasts stand.

[Ordered replay](../scripts/route_replay/routes.py) checks each singleton against its sealed fitting receipt. It verifies the schedule digest, first successful index, failed attempts before it and their reasons, model identity, flags, full curve and aggregate curve digest. Later comparison methods cannot displace a valid earlier result. A fresh request follows the same order, without lookup by event or fitted scores. Invalid input, changed artifacts and missing methods fail closed. Nothing is clipped.

An equation parent requires one adapter-supported primary across **all** fitting events. Numerical-only parents retain their original parameters for provenance. A forecast from a numerical-only parent receives no mechanism credit, even when its first predictor succeeds. An equation falling back on a new request also receives no credit on that request. The flag `scientific_eligible` means eligible for independent review. It never certifies a mechanism. All legacy numerical-only markers are preserved.

## Public interface

For a fresh numbered training packet, call `scripts.route_replay.assemble.export(construction, expected, packet, formal, out)` after running the existing constructor and portable export. Pass the construction directory with `delivery/` and `portable/`, the externally recorded digest of `portable/manifest.json`, the numbered training packet directory, its public `Task` and a new, separate output directory. This is an alternative to first-method-only snapshot assembly, before any revision. Its historical work counter starts at zero. The lower-level `routes.fitting` also accepts a loaded decision, model pool, fitting schedules, original comparative replay and expected forecast digest.

For the historical cohort, the parent and control manifests have one entry per original fitting assignment. Use the parent with the **same key** for each new policy. The optional training accessor reads only the explicitly supplied training directory. It restores spelling and target order without changing units or normalization.

```python
from pathlib import Path
from scripts.formal_evaluation import identity as ids
from scripts.route_replay import api

root = Path("output/orion-route-replay-20261226")
pilot = Path("output/orion-expansion-pilot-20261226")
manifest = ids.read(root / "parents/manifest.json",
                    "5d1a710da2659ff62f811756072fba9b05b9e51ddb37bcd01b7d6402ca854d3f")

def fitting_input(key):
    folder = root / "parents" / key
    pin = manifest["tasks"][key]["parent"]
    parent = api.load_parent(folder, pin)
    public = api.training(folder, pin, pilot / "tasks" / key / "fit/compiled/packet")
    equation = parent["record"] if parent["kind"] == "equation" else None
    return equation, public
```

The parent's `record`, `proof` and `predicted` use numbered roles. `names` maps numbered to public names. The training view contains `rows`, `targets`, `predicted`, `events` and `names`. The actual event route determines each prediction. For new schedules use `api.predict(folder, pin, requests)` in numbered coordinates or `api.predict_public(folder, pin, requests)` for public curves. Requests consist only of time, initial target readings, inputs, auxiliaries and covariates. Diagnostic flags retain numbered names. The same calls work with `reference/<key>` and its `reference` pin. The child's numerical definition, where present, is in `selection.json`. The immutable prior order and coefficients reside under `base/`.

## Reproduction and custody

The CLI below expects the original training-only study archive, including terminal receipts, executable source hashes and the portable construction and connected revision directories. Those large files remain local. The original fit identity fixes all jobs. For the three terminal exceptions, the fit identity alone did not bind a protected model, so we separately pinned **all** portable manifests before replay. The register command reproduces that additional custody step. The optional rubric digest identifies an independent public-text review. No rubric contents reach fitting.

```bash
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 OMP_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
V=$PWD/.venv/bin
D=output/orion-expansion-pilot-20261226
R=output/orion-route-replay-20261226
"$V/python" -Bu -m scripts.route_replay.register --pilot "$D" --fits b35c14e702c195ea7075435dd2346165fbe799ab263908a566673ba1734105be --out "$R/protocol.json" --rubric 528a6f29ee85104bedde8c106453a5dbbdcd099e1ae82a75c499c877736135df
"$V/python" -Bu -m scripts.route_replay.parents --pilot "$D" --root "$R" --protocol "$R/protocol.json" --expected 6ac913593d52b5600952b0a3664594211107770ec0e73662dc516a5bf5baa375 --workers 2
"$V/python" -Bu -m scripts.route_replay.reference --pilot "$D" --root "$R" --protocol "$R/protocol.json" --expected 6ac913593d52b5600952b0a3664594211107770ec0e73662dc516a5bf5baa375 --workers 2 --parents-pin 5d1a710da2659ff62f811756072fba9b05b9e51ddb37bcd01b7d6402ca854d3f
"$V/python" -Bu -m scripts.route_replay.issue --packages "$R/reference" --expected a8d484c6e75b7e927f92292d2d5c63dc1803635469ea637a31ab67fe44c06899 --staging "$D/staging.json" --stage-pin 812b736c039ee211ef76ea52a85af956b975dabb3ccb6bd0bffc9658af6cb6f1 --requests "$D/requests" --out "$R/issued" --workers 2
"$V/python" -Bu -m scripts.route_replay.issue --packages "$R/parents" --expected 5d1a710da2659ff62f811756072fba9b05b9e51ddb37bcd01b7d6402ca854d3f --staging "$D/staging.json" --stage-pin 812b736c039ee211ef76ea52a85af956b975dabb3ccb6bd0bffc9658af6cb6f1 --requests "$D/requests" --out "$R/parent-issued" --workers 2
"$V/python" -Bu -m scripts.route_replay.verify --root "$R" --pilot "$D" --issued 6e5e71f5197868b15a0fab15263231e9f6cd5ae8b20644b49a9e2f18fc6a5dd4 --previous 102c367427bcd0d11027d4d93ddfc4bf1a964a709218157801a9d083908e9408
"$V/python" -Bu -m scripts.route_replay.edges --root "$R" --pilot "$D" --expected 5d1a710da2659ff62f811756072fba9b05b9e51ddb37bcd01b7d6402ca854d3f
```

Reissuing with `--replay` reverses schedule order, recomputes each singleton and requires identical archived results. The parent and reference commands verified identical manifests on resume. All digests below are canonical artifact hashes. Issuance has no outcome argument. The verification joins earlier model receipts and forecast arrays only after sealing.

| Artifact | Digest |
|---|---|
| Registration | `6ac913593d52b5600952b0a3664594211107770ec0e73662dc516a5bf5baa375` |
| Initial parents | `5d1a710da2659ff62f811756072fba9b05b9e51ddb37bcd01b7d6402ca854d3f` |
| Historical decisions | `a8d484c6e75b7e927f92292d2d5c63dc1803635469ea637a31ab67fe44c06899` |
| Historical forecasts | `6e5e71f5197868b15a0fab15263231e9f6cd5ae8b20644b49a9e2f18fc6a5dd4` |
| Parent forecasts | `514821f42bdda118aa38ebf14cae9dae7fe4757a93056deadb4dbfdd83e40682` |
| Comparison audit | `d6bfd31637880b7d97dd0c57b98f66cfba3f09d03a3ce5d9797f462e30659c1d` |
| Parent partial derivatives | `0a853bae68e4c4c54b835bf79c770c18b5bbde742074f52e42fcf73b4fa27645` |

## Coverage and effort

All 27 construction parents replayed. There were 23 single-equation parents and four numerical policies. On fitting schedules the 288 trajectories comprised 256 equations, 12 numerical references and 20 persistence substitutions. Historical revision reuse required the exact archived selection, slot receipts, original scales, method and fitting curves for the 24 successful exports. The remaining three cases reproduced the earlier first-only exception, passed ordered replay and retained their numerical order, with no new fitted graph.

| Historical reference after corrected export | Equation | Linear reference | Persistence | Total |
|---|---:|---:|---:|---:|
| Full training replay | 144 | 0 | 0 | 144 |
| Forecast of omitted training half | 112 | 14 | 18 | 144 |

All 264 original curves, including all 120 earlier omitted-event forecasts, matched exactly. Of the 24 repaired omissions, six used the numerical reference and 18 used persistence. The fresh controls provide numerical coverage. This change does not increase equation coverage. No omitted losses enter this report.

The historical revision used 413 slots (184 refit, 138 expansion, 36 focused and 55 route slots), 9,923 optimizer callbacks and 978 endpoint audits. Each slot allowed 36 calls and three audits. Four numerical-only fits had no protected revision slots. The three new policies share construction work and have their own equal opportunity budget. Historical elapsed time combines stages and cannot establish the incremental cost of constructing a parent. Resuming these exports performed zero new fits or model calls to a language service.

## Signed parent audit

[edges.py](../scripts/route_replay/edges.py) works only on fitting schedules of the equation parents. It integrates each issued field again, using the finer RK4 grid that produced the actual forecast. A recovered method's runtime resolution is checked per event. All measured starts and forcings retain public units. The compiler substitutes the fitted constants and inlines algebraic terms. The Jacobian differentiates each full state rate with respect to every state and supplied forcing, holding the other arguments fixed. Equal and opposite terms can therefore cancel. A two-sided finite-difference check at every sampling knot independently verifies the derivative evaluation.

The `edges` list includes self-dependence and inactive entries. Filter on `active`. A plus or minus requires at least one nonzero derivative and none of the opposite sign. A mixed sign requires both. Zero means all sampled derivatives are zero. `symbolic_zero` reports the compiler's stronger zero detection. This convention sets no practical importance threshold. The audit withholds unsupported signs for nonsmooth fields, non-identity target readouts or unverified coordinate transformations. Model mismatches halt verification.

All 23 equations replayed, with a maximum absolute trajectory discrepancy of 1.67 × 10⁻¹³ and a maximum absolute difference between analytical and centered partials of 2.73 × 10⁻⁹ over 153,856 sampling knots. They contained 26 measured dynamic coordinates and 43 hidden coordinates, with no measured-to-hidden rate edges or edges between different hidden states. The nine full fits contributed 10 and 16 coordinates respectively. The two percept cross-effects had opposite signs in each of their three fits. These are pre-revision results. A local rate derivative does not give the total response of a feedback system. A hidden coordinate can reverse sign under reparameterization, and neither its physical identity nor its necessity follows from this audit.
