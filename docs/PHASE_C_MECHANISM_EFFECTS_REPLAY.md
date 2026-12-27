# Reproducing the mechanism experiments

[Findings](PHASE_C_MECHANISM_EFFECTS_RESULTS.md) · [Mathematical argument](PHASE_C_MECHANISM_EFFECTS_THEORY.md)

## Read and check the portable evidence

Open `REPORT.html` locally. The `Explore` section offers all 24 reviewed fits and 16 training events per system. The original curves are plotted in measurement units. The other plots show derivatives in training-scaled units at the same elapsed times. The browser uses 32-bit copies for display and the archive contains full-precision arrays.

After checking the externally supplied SHA-256, use trusted copies of `verify.py` and `replay.py` in the same directory. Equivalently run the two files from `scripts/mechanism_effects/`. Both tools read the archive directly. They never execute archived program text. Replace `DIGEST` with the 64 hexadecimal digits supplied separately. The adjacent `.sha256` file is convenient for an integrity check when it is obtained from a trusted source.

```bash
python verify.py mechanism-effects.zip DIGEST
python replay.py mechanism-effects.zip DIGEST --panel-only
python replay.py mechanism-effects.zip DIGEST
```

- `verify.py` needs Python 3.10+ and its standard library. It verifies the outer digest and inner manifest, rederives the exact control moments, recomputes aggregate counts, checks every stored sensitivity range and recalculates training loss from 416 target trajectories. It does not independently prove the external answer key.
- `replay.py` also needs NumPy and CasADi. We used Python 3.12.16, NumPy 2.3.5 and CasADi 3.7.2. With no repository, fitting logs or raw proposals, this check integrates the exported scalar equations and compares training NMSE. Default coverage is all 873 slots. The panel option limits it to 24. Both settings separately compare 30 free input responses on the review panel by differentiating a complete numerical step with respect to state and a persistent input increment. The main study integrates a continuous variational system. They use the same RK4 discretization, which makes this a test of implementation consistency. The finer grids and the direct perturbations test other failure modes.
- The original experiment and the offline checks solve the initial value problem without feeding later target values into the dynamics. Those measurements enter only the error calculation. The original fitting process is outside this package. No validation or test outcomes are needed.

## Data dictionary

`evidence.json` contains the nine systems under `cases`. Each includes the public mechanism text and channel roles, names, positive scales, all fitted realizations keyed by slot, the selection flag, prior checks, optional mathematical probes, analytical certificates and numerical summaries. The 24 earlier independent assessments and follow-up comparisons are under `review`. `controls` pairs each of the 48 problems with its sealed estimate and independent answer. `sources` lists the receipt identities.

For every system, `curves.json` includes all training schedules and measured targets. It also includes predicted training curves and concatenated effect traces for the 24 reviewed fits. Split each series into contiguous segments of lengths `trace.sizes`. Each segment includes the initial instant with the right-hand limit of the intervention. Ranges and counts exclude preparation points. `summary.json` contains aggregate counts. `controls.csv`, `effects.csv` and `proposals.csv` are flat exports for comparing methods, source–target combinations and the effects associated with the earlier structural proposals. The figures are available separately as PNGs.

### Exported equations

Each `cases[case].models[slot].equation` contains a directed acyclic arithmetic table. All indices are zero-based. `terms` is a list of rows.

- `["number", value]` stores a finite real coefficient at the precision deployed.
- `["state", i]` reads state \(i\). `["port", j]` reads supplied signal \(j\) in the public order `u`, followed by any fixed preparation ports in `prepared`.
- Other rows apply a named unary or binary operation to earlier row indices. `rates` and `outputs` list the indices of the time derivatives and measurement functions. `replay.bind` is the complete allowlist. A forward reference, an invalid index or an unknown operation fails.
- `initial` gives one column per schedule and one row per dynamic coordinate. When the internal solver uses a displacement from a shared hidden initial value, the offset is already incorporated in the table. Do not add the initial value a second time. Fixed preparation ports are constant throughout the event, even when perturbing an input.
- Divide supplied values by the positive factors in `units.scale` and elapsed increments by `units.duration`. Apply linearly interpolated forcing and classical RK4 with `substeps` steps per observed interval. Multiply outputs by their scales to recover measurement units. For each target divide the errors after the initial sample by `units.sd`. Average the squared errors equally across events and targets.

### Reading the effect fields

| Name | Meaning |
|---|---|
| `direct` | Change from the current source value with internal state held fixed |
| `local` | Initial hidden return per unit duration \(B(t)C(t)\) |
| `via` | Contribution from internal motion during the sustained intervention \(B(t)E(t)\) |
| `clamped` | Sum of the direct and internal contributions. Endpoint is a rate for differential observations and a level for algebraic observations. |
| `free` | Freely evolving level sensitivity to a supplied input |
| `frozen` or `bypass` | Level sensitivity with hidden states following their reference paths |
| `contrast` | Difference between the free and blocked responses |
| `alignment` | Product of blocked and difference responses. A negative value indicates opposition. |
| `relay` | External input enters the hidden subsystem first and then remains in the measured subsystem after leaving it |
| `return` | Contribution with at least one transition from a measured state into a hidden state |

Use `free` directly. The separated routes may nearly cancel. The internal response to a clamped variable can be zero even if an input changes the hidden subsystem through a measured variable. The `return` category can include an acyclic path between distinct measured states.

## Recreate the original study from the research checkout

The original parent fits and nomination logs are the fixed inputs described in the [scope study](PHASE_C_MECHANISM_SCOPE_REPLAY.md). That checkout uses the v2.2 development benchmark at `007a92dd3f94c23bd5393f45779125499e8fd039`. The independent control inputs, key and earlier judgments live in separate ignored folders on the research machine. They are not required for the two portable checks. The full reproduction also uses SciPy 1.16.3, pandas 2.3.3 and Pydantic 2.12.5 in the original project environment. The study method digest is `21dca5e0554490582cf877c0b06ef543f52931875886ec221c09daac7c09b3a0`.

The design and independent predictor were committed before unblinding the control answers. The independent predictions have digest `6a891d01b3b2d0290da10130c031590e1ffb4833b7c91af242db729491aeffbe`. Answer-key access begins in `controls`. The independent reviews enter at the final reporting stage. The effect calculations use the earlier roster without access to the judgments. The fitted equations, simulation rules and prior grades never change.

```bash
set -eu
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
mo=output/mechanism-scope-20261227
eo=output/mechanism-effects-20261227
ec=output/orion-effect-controls-20261227
orv=output/orion-obligation-review-20261227
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/$eo/mpl" XDG_CACHE_HOME="$PWD/$eo/checks/cache"
mkdir -p "$eo/checks"

python -m scripts.mechanism_effects.predict "$ec/inputs.json" cef266b5cd302e5a1c32abb6129cc384d08486bb2ca29d517d784bd34b4a72db "$eo"
python -m scripts.mechanism_effects.controls "$eo" 6a891d01b3b2d0290da10130c031590e1ffb4833b7c91af242db729491aeffbe "$ec/key.json" 1e1140968f66657a5fa08a2ad5a1a2be44bfa5a3cc739c22dbd1c3a98dff84e7

python -m scripts.mechanism_effects.cohort output "$mo" "$eo/study" --panel-only
python -m scripts.mechanism_effects.cohort output "$mo" "$eo/study"
python -m scripts.mechanism_effects.traces output "$mo" "$eo" a4612019f51d2d612070a2d15f4a27faca0bd5bc78f9c04c68a3efb3040b3b48
python -m scripts.mechanism_effects.refinement output "$mo" "$eo" 0ba02e4d23bc78a88c2d4747285a857c9173a399a4ad1fc171ca6eb152f153c5 0542470be5dbab640fbf5afbd274184ee0361f4fec0aec472ba1e8efea47ca8b
python -m scripts.mechanism_effects.relabel output "$mo" "$eo" 0ba02e4d23bc78a88c2d4747285a857c9173a399a4ad1fc171ca6eb152f153c5
python -m scripts.mechanism_effects.resolution output "$mo" "$eo" 0ba02e4d23bc78a88c2d4747285a857c9173a399a4ad1fc171ca6eb152f153c5
python -m scripts.mechanism_effects.partition output "$mo" "$eo" 0ba02e4d23bc78a88c2d4747285a857c9173a399a4ad1fc171ca6eb152f153c5
python -m scripts.mechanism_effects.stability output "$mo" "$eo" 0ba02e4d23bc78a88c2d4747285a857c9173a399a4ad1fc171ca6eb152f153c5 79d3ae338fe466e917b9679e46a2f9fc9499a3a41bbca2c1b5183f3a18e3b587
python -m scripts.mechanism_effects.balanced output "$mo" "$eo" 0ba02e4d23bc78a88c2d4747285a857c9173a399a4ad1fc171ca6eb152f153c5 79d3ae338fe466e917b9679e46a2f9fc9499a3a41bbca2c1b5183f3a18e3b587

python -m scripts.mechanism_effects.anonymous output "$mo" "$eo"
python -m scripts.mechanism_effects.report output "$mo" "$eo" "$ec" "$orv/private/equations/initial.json"
python -m scripts.mechanism_effects.bundle "$eo"
```

Repeated runs reuse immutable per-fit receipts. Append `--verify` to a computation from `cohort` through `anonymous` to recompute its results against the stored identity. For a new experiment, choose a fresh folder and record the resulting identities separately. The audit in `report` intentionally targets the original preregistered run plus its marked supplements. It rejects a different roster or different input digests. Pinned source edits affecting receipt identity require fresh checkpoints. The numerical hardening after the first decomposition produced exactly the same computed records for 873 partitions and both 24-fit stability checks. The original checkpoints were retained separately.

## Numerical conventions

1. The deployment calculation reproduces loss to relative tolerance \(10^{-8}\) and absolute tolerance \(10^{-10}\). Deployment uses 8 RK4 substeps per recorded interval for 872 equations. One inherited fit uses 16 to match its original deployment. Compare successive doublings of the integration resolution, stopping at a scaled maximum difference of \(10^{-5}\) or at eight times the deployment count. Scaling is per response, dividing maximum absolute error by the larger of one and the maximum absolute fine response. A secondary check doubled twice more for each flagged fit.
2. For each time point after preparation, count a sign only for a value larger in magnitude than twice the successive-grid difference plus \(\max(10^{-10},128\,\epsilon_{\rm machine}\max |v|)\). An unresolved grid takes precedence. This is a numerical screen. Only the separate analytic certificates establish all-time signs.
3. Compare nonlinear copies of the equations at positive displacements. The primary check uses powers \(2^{-10},2^{-13},\ldots,2^{-28}\) with two-dose extrapolation. The secondary check uses \(2^{-10},2^{-12},\ldots,2^{-32}\) with three-dose extrapolation. Decide convergence independently of the derivatives at \(2\times10^{-5}\) and require agreement within \(10^{-4}\). The original inconclusive result remains visible.
4. Repeat with the internal transformation \(-H\operatorname{asinh}(z)\), where \(H\) is lower bidiagonal with diagonal one and subdiagonal \(1/2\). The original integrator and comparison threshold apply. Separately test the analytically tractable linear controls with exact reflections and shears.
5. For every numerically unstable partition, compare a 72-digit sensitivity integration to propagating the total separately in ordinary precision. The Jacobians and reference solution retain the original numerical precision. Stability of the total never licenses summing rounded component curves.
6. The figure examples are editorial choices from the completed results. System names, example labels, prior judgments and the display order are never consumed by the mathematical method. The browser smoke test in `smoke.js` can be appended as a final script to a disposable copy of the page. It exercises every selectable model, source, target and schedule and all 48 control records.
