# Separating equation support from fitting path in the expanded feedback family

## Registered comparison before joint refits

This is a retrospective experiment on the previously studied public signed
feedback training packet. The original question and the choice of the
six-term hypothesis were informed by that development work. No official
validation, test, simulator access, synthetic evaluation, new commands,
trajectory-specific repair or prospective claim.

The support is an ordered list of added terms. Keep the original v4 dynamics,
parameter ranges, integration scheme, normalization, shared preparation,
measured initial output and matched-start decay rule unchanged. For every
single-deletion assignment in the [prior study](PHASE_C_ORION_SINGLE.md),
verify the exact 15-record parent and the original broad-search receipt.
Run both of the following controls.

1. **Clean support.** Keep only the term names chosen by the broad search on
   the same 15 events. Use no fitted value from that expansion.
2. **Hindsight support.** Keep only the ordered names from the full-data
   broad choice. They are `speed/MMM`, `storage/Qv`, `recovery/xx`,
   `recovery/MM`, `storage/xxx`, `speed/MMx`. Never use any other information
   from that fit. Its term names already reflect access to the omitted
   observation. Keep its results separate and ineligible for routine use.

Both arms start from the same assignment's original v4 parent with **all**
added coefficients zero. Jointly fit all free coefficients using one
`graph_family.optimize.Panel.fit` call per arm, with 720 objective calls as
the cap (four times the earlier per-step cap). Use the same free unforced
rollout loss, exact discrete sensitivities and stopping and qualification
checks, including only Panel's existing internal activity and stress checks.
The cap is matched. Solver usage, number of free coefficients and historical
cost of discovering the supports can differ. There are 32 calls to the
fitting procedure. No promotion across arms, restarts, discretionary
fallbacks or scoring-driven stopping. Preserve failed fits and all reviews.
Identical supports must produce identical trajectories from the same parent.

Seal every decision before forecasting from time, supplied commands and
initial readings alone. Seal every clean and hindsight curve before scoring.
The descriptive primary comparison is paired post-initial NMSE on each
subset's retained output variance. Also report the common all-event
variance retrospectively. Compare all-event means only at complete coverage
with no numerical review. Report means over the joint eligible intersection
separately if needed. Retain all 16 individual results and signed peak delays.
Use the original v4, and the original sequential broad fit using the same
subset support, as context. Neither is a matched new fit. The clean versus
hindsight joint comparison measures sensitivity to replacing the support at
one initial condition and budget. The historical versus clean joint
comparison changes optimizer path, selection and effort together. Neither
separates local minima from global expressive limits.

## Results

**Changing terms affected the predicted curves more than changing the
fitting path did in this control. Neither change reliably recovered the
two difficult responses.** The six terms are a hindsight diagnostic only.
The unexpanded v4 had the lowest mean omitted error on the common cases.

The 32 new joint fits finished in 5 min 49 s including receipt checks with
two single-threaded workers. The subset arm used 4,064 residual calls and
the hindsight arm 2,542. Three subset fits (001, 005, 009) and one hindsight
fit (005) used all 720 calls. All other fits stopped on objective change or
step size. Twelve subset and fifteen hindsight results qualified. Five
endpoints exceeded the training grid tolerance, listed below. All other
checks passed, including every eligible DOP853 forecast. Numerical
qualification does not establish optimality.

| Comparison on the same 11 qualified omissions | Mean retained NMSE | Mean omitted | Median omitted | Worst omitted | Mean omitted on common variance |
|---|---:|---:|---:|---:|---:|
| Original v4 | 0.06044 | 0.26900 | 0.13473 | 0.83756 | 0.27100 |
| Sequential broad search on 15 events | 0.01791 | 0.66726 | 0.30516 | 2.87535 | 0.67023 |
| Joint, subset terms | 0.01829 | 0.64911 | 0.30516 | 2.87534 | 0.65180 |
| Joint, hindsight terms | 0.01719 | 0.46205 | 0.09882 | 2.24190 | 0.46378 |

Only the two historical controls have complete 16-event coverage. Their
respective mean NMSEs were 0.35454 and 0.60369. The shared 11 exclude the
largest original v4 error (002). Comparing a qualified mean against another
method's all-event result would be misleading.

- **Changing terms.** Among the 11, hindsight yielded lower omitted NMSE on
  six, higher on two, and exactly the same on three. On 000, 014 and 015
  identical ordered terms gave identical trial records and curves. The mean
  absolute change in omitted NMSE across 11 was 0.21079. About 82% of the
  net mean improvement came from 001, 007 and 008. Even in the four pairs
  with different terms but six additions on both sides, the means were
  0.84523 for subset terms and 0.65470 for hindsight, with only four
  comparisons. The subset search used two to six terms across all events.
- **Changing how the same terms were fitted.** Comparing the sequential
  search with the subset joint fit on those same 11 gives mean absolute
  change 0.02175 and median absolute change 0.00151 in omitted NMSE.
  On 013 the earlier sequential solution attained optimizer loss 0.01301
  versus 0.01985 for the joint solve with exactly the same terms and bounds.
  This proves a better feasible fit existed there. Yet the earlier solution
  gave *higher* omitted NMSE (0.60845 versus 0.39395). A lower fitting loss
  need not resolve the transfer error.
- **Interpretation.** The two changes are sensitivity comparisons. They
  cannot apportion a fraction of variance to optimization versus structure.
  The term lists embed different information and can change dimension and
  optimizer conditioning. The sequential search also spent a different
  budget. All complements overlap. Historical results informed the question,
  and the joint fits used one starting point each. Neither deficient data
  coverage nor poor optima elsewhere nor limits of this family can be ruled out.

### Two difficult responses

On **train_002**, the subset chose `recovery/MM` and `speed/QQQ`. Its sequential
and joint fits agreed to within 0.000087 raw output units at every forecast
time. Both placed the maximum at 21.7 versus 39.9 observed. Both had training
NMSE 0.04775 and omitted NMSE about 1.8579. Hindsight reduced retained loss
to 0.03147 but failed the grid check. Its diagnostic waveform still peaked
16.7 time units early. No qualified hindsight comparison is available here.

On **train_008**, the subset chose `recovery/QQ`, `speed/MMM`, `speed/Qx`
and `speed/Q`. The two fitting paths agreed within 0.000042 raw units.
They reduced retained NMSE from the parent's 0.05586 to 0.01481 but
moved the maximum from 0.7 to 19.1 (observed 0.6). Hindsight reduced
omitted NMSE relative to the subset refit, yet the maximum still occurred
at 17.9. The observed output stays low with repeated small oscillations.
Both expanded models predict much larger excursions and remain too high.
Mean predicted minus observed output was +5.44 for subset terms and +5.09
for hindsight. Squared mean bias explains 70% and 79% of their respective
raw post-initial MSEs. A timing adjustment alone cannot remove this offset.

### Every omitted training event

The first two counts are the number of added subset terms and how many
are shared with the six-term hypothesis. Each score uses the corresponding
15-event variance. Each Δ is the predicted minus observed time of the
first global maximum after initialization in the original time units.
Nearby peak heights can make this landmark jump between cycles. For 014
the observed maximum was at 53.9. The joint fit had peaks near both 1.9
and 53.5 but its first one was slightly higher. † marks excluded
illustrations only. The training mesh discrepancies were 0.003673 (003),
0.001240 (004), 0.001747 (005), 0.002424 (009) for subset terms and
0.001406 (002) for hindsight.

| Event | Added | Shared | v4 | Δ | Sequential | Δ | Subset joint | Δ | Hindsight joint | Δ |
|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|
| train_000 | 6 | 6 | 0.02351 | -0.30 | 0.00801 | -0.30 | 0.00649 | -0.40 | 0.00649 | -0.40 |
| train_001 | 6 | 2 | 0.33093 | +3.70 | 2.06748 | +19.00 | 2.06985 | +18.90 | 1.55332 | +20.40 |
| train_002 | 2 | 1 | 1.99853 | -17.60 | 1.85792 | -18.20 | 1.85790 | -18.20 | 2.45900† | -16.70† |
| train_003 | 5 | 1 | 0.08486 | +1.10 | 0.09297 | +0.10 | 0.05783† | +25.20† | 0.03107 | -0.40 |
| train_004 | 6 | 1 | 0.15162 | +1.30 | 0.07171 | +25.30 | 0.07197† | +25.30† | 0.08199 | +25.20 |
| train_005 | 6 | 0 | 0.45250 | +12.20 | 0.28635 | +14.70 | 0.37448† | +14.90† | 0.26353 | +13.30 |
| train_006 | 5 | 0 | 0.13473 | +0.20 | 0.03615 | -2.40 | 0.05355 | +0.20 | 0.08649 | -0.40 |
| train_007 | 5 | 1 | 0.62636 | +0.20 | 0.63491 | -0.40 | 0.63493 | -0.40 | 0.09882 | -0.50 |
| train_008 | 4 | 1 | 0.83756 | +0.10 | 2.87535 | +18.50 | 2.87534 | +18.50 | 2.24190 | +17.30 |
| train_009 | 6 | 2 | 0.02607 | +0.00 | 0.01013 | +0.00 | 0.01965† | -0.10† | 0.04009 | -0.50 |
| train_010 | 5 | 1 | 0.02125 | +0.70 | 0.17643 | -1.60 | 0.17599 | -1.60 | 0.01706 | +0.30 |
| train_011 | 6 | 1 | 0.45034 | +0.60 | 0.61193 | +0.20 | 0.61194 | +0.20 | 0.52089 | +1.10 |
| train_012 | 6 | 1 | 0.42853 | -4.30 | 0.30516 | -3.90 | 0.30516 | -3.90 | 0.40276 | -4.40 |
| train_013 | 6 | 3 | 0.05877 | +0.40 | 0.60845 | +33.10 | 0.39395 | +34.30 | 0.14184 | +35.40 |
| train_014 | 6 | 6 | 0.02353 | -0.30 | 0.00801 | -52.00 | 0.00650 | -52.00 | 0.00650 | -52.00 |
| train_015 | 6 | 6 | 0.02349 | -0.30 | 0.00800 | -0.30 | 0.00649 | -0.40 | 0.00649 | -0.40 |

## Post-hoc sensitivity to numerical resolution

After the primary scores were known we applied the existing
`graph_family.resolution.Audit.check` to all five excluded endpoints.
That procedure checks factors 2, 4, 8 and 16, stopping at the first
successful comparison of a mesh with its twice-finer counterpart or a
non-mesh failure. We rechecked the original rejection at each endpoint.
**All five passed at factor 4** (fourfold versus eightfold RK4). The
largest disagreement fell to 0.0002452. Independently integrating all
75 retained trajectories across those five endpoints with DOP853 gave
a maximum discrepancy of 0.00001565 against eightfold RK4. These are
in units of the retained output standard deviation. We did no optimization.
The fitted points, 64 issued curves and primary 11-pair summary are unchanged.

| Sensitivity only | Covered | Mean omitted NMSE | Median | Worst | Common variance mean |
|---|---:|---:|---:|---:|---:|
| Original v4 | 16/16 | 0.35454 | 0.14317 | 1.99853 | 0.35157 |
| Sequential broad | 16/16 | 0.60369 | 0.23139 | 2.87535 | 0.60260 |
| Joint, subset terms | 16/16 | 0.59513 | 0.24058 | 2.87534 | 0.59319 |
| Joint, hindsight terms | 16/16 | 0.49739 | 0.09265 | 2.45900 | 0.49524 |

Using all 16 pairs, hindsight wins eight, loses five and ties three.
The mean absolute change is 0.19300 when changing terms and 0.02327
when changing the fit path on the same subset terms. These estimates
include the five † entries from the primary table. On 002, hindsight
improved retained loss (0.04775 to 0.03147) while worsening omitted
loss (1.85790 to 2.45900). On 008 the direction reversed. Retained loss
rose from 0.01481 to 0.02744 and omitted loss fell from 2.87534 to 2.24190.
The finer check resolves a numerical qualification issue. It leaves the
forecast errors intact. This is an additional retrospective analysis and
cannot be used to select a deployed model.

## Reproduction and scope

The only information the new solver receives is a 15-record subset, its
verified parent and an ordered list of term identifiers. The hypothesis
reader verifies the source seal, then extracts only the term list. The
full-data expansion never enters the optimizer as a numerical point.
The driver checks each subset parent against the previous single-deletion
receipt, verifies the historical subset search and freezes both term lists
per assignment. Its hashes bind the upstream graph code, the new solver,
runtime, data assignments, historical per-subset sources and budgets. The
full-data artifact is intentionally represented by the terms alone.

Run from this checkout with the prior public training studies available.
The packet path and example IDs are reporting arguments only.

```bash
set -euo pipefail
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
P=artifacts/phase-c-development-final-v2/public/phase_c_alien_device_unknown_device_mechanism_canonical_functional_hard_reset_v1
E=output/device-evidence-20261220
U=output/orion-support-20261220
ARGS=(--public "$P" --root "$U/panel" --parents output/orion-single-20261220/panel
  --prior "$E/singles" --hypothesis "$E/all/full/broad/choice.json")
.venv/bin/python -m scripts.orion_support.joint "${ARGS[@]}" --workers 2
for stage in issue score verify; do
  .venv/bin/python -m scripts.orion_support.panel "$stage" "${ARGS[@]}"
done
.venv/bin/python -m scripts.orion_support.finer "${ARGS[@]}"
.venv/bin/python -m scripts.orion_support.finer "${ARGS[@]}" --verify
MPLBACKEND=Agg MPLCONFIGDIR="$U/mpl" .venv/bin/python -m scripts.orion_support.figure \
  --root "$U/panel" --public "$P" --examples train_002 train_008
.venv/bin/pytest -q tests/test_orion_support*.py
.venv/bin/ruff check scripts/orion_support tests/test_orion_support*.py
```

Rerunning the fitting command uses verified checkpoints, including recorded
failures. `issue` may only start with a complete 32-fit decision ledger.
`score` requires an existing forecast seal and reproduces all curves before
comparing them with the original training recordings. `verify` also requires
the exact score receipt. The forecast and scoring stages check fine-grid
qualification, re-evaluate the optimizer objective, verify matching initial
readings and compare independent DOP853 integration to fourfold RK4.
The maximum permitted normalized discrepancy is 0.001, both for training
grid refinement (twofold versus fourfold RK4) and forecast review
(DOP853 versus fourfold RK4). These are numerical checks only.

The supplementary display of disqualified endpoints was specified after
seeing early training mesh failures, before issuing or scoring any omitted
curves. These values appear in a separate field on the failed record.
They never supply a replacement or enter the registered paired results.

All 32 historical parent and broad waveforms matched their archived
forecasts exactly. A separate calculation with scalar sums reproduced the
scores, including the supplementary illustrations. One-worker resume
reused the two-worker checkpoints and gave the same decision seal.
Replaying the full panel reproduced both forecast and score receipts.

| Primary artifact | SHA-256 |
|---|---|
| Initial protocol excerpt in `protocol.md` | `a166ef3783f97976fab78a190ecfc63a36f7ff57abd87f45475939fd898d3bd1` |
| Joint plan | `573c1c5c5952ad332706bdd538da058c10bc97e00899930775c1e1798823978f` |
| Decisions | `7b4a8bb1696428a115eaa0763319ac585f9df8599feee45c51418786bb045440` |
| Forecasts | `be7ff6b6e3a61fcd38578993733984508e9880c6191b5778a35dbca5200d671f` |
| Scores | `a8e25193f8bfbef8157dbb1eda1cb8d30774d8240dafed9760b2fd92d038e370` |

The separate `resolution/sensitivity.json` seal is
`c78118761cc13c0f137b23053200734efc401cf7e5149433cf188cc69717acd2`.
