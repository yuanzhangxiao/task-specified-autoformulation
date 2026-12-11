# Freeze decision for the deterministic public forecasting pipeline

**Scope of the tag.** This is the numerical forecasting reference. The [integrated construction experiment](PHASE_C_PATHWAY_CONSTRUCTION.md) retains the earlier staged public mechanism and target-composition requirements and reapplies them before every fit.

**Freeze the executable forecasting procedure at `e615609` and its CSTR-hard primary. Record a T2-easy abstention.** Both tasks ran from their public specifications and training events under the same command. The procedure made 15 fits including refits, used no previous model or proposer, and required no human equation or parameter choices during the run. This is a reference for the supported model families. Mechanistic recovery and coverage of the entire suite remain open. [Validation curves, equations and candidate decisions](../output/public-freeze-rehearsal-20261206/REPORT.html)

| Registered task | Distinct base + revision candidates | Passed fitting and confirmation admission | Fits including all-training refits | Primary validation NMSE |
| --- | ---: | ---: | ---: | --- |
| CSTR-hard | 2 + 2 | 4 | 8 | 0.002188 |
| T2-easy | 4 + 2 | 0 | 7 | Abstained |

## What was fixed

The settings were committed before fitting. The final implementation was committed before the first benchmark run. The same routine reads roles, units, forecast-time observations and initialization permissions, with the target inventory determined by the public release. Both releases allow the observed initial target values; CSTR requires a common hidden preparation. The single optional memory has a shared zero initial deviation, which also fits the T2 preparation contract. The model uses continuous piecewise-linear supplied inputs and autonomous joint target forecasts after time zero. Scientific priors include the mathematical equation vocabulary, reviewed sign conventions, and a small parser for public causal and delayed pathway statements. No simulator equations, historical fitted parents, or held-event latent-initial fitting enter the constructor.

1. Fit on eight complete public training events. Enumerate up to four terms per target from levels and same-unit differences, and repeat with the additional option of changes to supplied inputs. Keep two joint structures per vocabulary using observed training interval changes. Collapse duplicate structures. Changes to supplied signals can be written as output coordinate transformations of an ordinary ODE.
2. Before fitting, check graph closure and whether equal initial information and equal upstream input histories force a pair of predicted trajectories to coincide. The registered pointwise tolerance is 0.01 fitting standard deviations per target. A witness excludes simultaneous agreement on that pair at that tolerance. This threshold is separate from the average forecast criterion. The screened families in this run had no such witness.
3. Fit shared coefficients by whole-event rollout. Use four different training events to detect a repeated shape failure. If triggered, nominate up to two one-state memory revisions with a fixed timescale of one tenth of median fitting-event duration. The data rank drivers on the diagnosed output. A delayed path explicitly recognized in the public task can reserve one slot. Public path omissions may be carried into a diagnostic fit to seed repair, and block primary admission. Bound numerical optimization to 30 reported function evaluations per fit and the entire search to 12 fits including refits per task. Finite-difference Jacobian work is additional.
4. Check all candidates on four separate training confirmation events. Require completeness, sampled target domains, absence of a known missing public path, and mean fitting and confirmation NMSE each at most 0.10. Refit admitted candidates and at most one previously designated diagnostic on all sixteen training events. Recheck before validation. Normalize each target by its original fitting standard deviation and weight targets and events equally.
5. Seal both training rosters first. Forecast all four public validation events per task using only permitted inputs. Among adequate candidates within absolute 0.01 NMSE of the validation minimum, prefer fewer added latent states, then fewer fitted coefficients, fewer failed generic shape checks, lower loss, and stable ID. Export either one primary or an abstention. The diagnostic exception cannot become a primary. Public validation had already been used in earlier research. These are development results.

## Why the outcomes differ

**CSTR-hard.** The algorithm selected a four-coefficient equation initialized at the observed temperature,

\[
\dot T=-343.673+57.2911 C_f+0.938375 T_f-1.19694(T-T_{jf}).
\]

It uses the level of feed concentration and omits the feed-concentration derivative present in the earlier scalar. It has no latent state. Both memories had lower fitting loss than this scalar, but higher validation NMSE (0.00406 and 0.00479). All four candidates were within the registered tolerance. The selected scalar passed 26 of 27 applicable validation shape checks. The single failure was turn timing on `val_001`. The score and the simple equation support its use as a forecast. A physical identification of the separate reaction-heat contribution remains unresolved by this automatic audit.

**T2-easy.** Every candidate omitted the required causal path from the meal input to plasma glucose. Supplied physiological trajectories carried enough information to obtain small errors without satisfying this intervention requirement. The revision rule tried an insulin-driven memory acting on disposal and a glucose-driven memory acting on glucose after a repeated error in the late glucose response. Neither added the missing meal path. The registered rule gave a slot to a recognized *delayed* requirement and a slot to a residual-ranked driver. It did not reserve a slot for each missing ordinary path. The defect here is in the scope of the search strategy; the admission check correctly stopped it.

The diagnostic glucose-memory model had validation NMSE 0.03196 (glucose 0.02099, insulin 0.04832, disposal 0.02657). It also predicted insulin of −1.658 pmol/L on `val_000`. Parameter fitting was unconstrained, followed by sign checks at the recorded times. This result justifies reporting a failed construction despite a competitive average error. It says nothing about whether a different admissible model can fit these data. The earlier reduced five-state T2 model started with supplied scientific structure and is a separate experiment. [Previous two-task rehearsal](PHASE_C_BOUNDED_REHEARSAL.md)

## What is frozen and what is still open

The two-task procedure completed its rehearsal, including a fresh run from an empty directory with identical receipts. Returning a deployable forecast on one of two tasks is the measured coverage. Complete mechanism attribution was established on neither task. The model families cover measured differential targets, coordinate-shift readouts and one optional linear memory. General latent algebraic systems, automatic scientific interpretation of arbitrary requirements, uncertainty-calibrated thresholds and the 20B arm are outside this version. The earlier CSTR-specific constrained correction search remains a separate study. No family was added after inspecting the results; the blind data stayed closed.

For a subsequent version, the specific T2 question is whether spending a revision slot on a proven missing required path before spending it on a shape error improves coverage. It can be tested prospectively against this frozen reference using an equal budget. Further CSTR-specific search is closed for this version.

## Reproduce and inspect

```bash
export VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
.venv/bin/python -m scripts.run_public_freeze_rehearsal
.venv/bin/python -m scripts.report_public_freeze_rehearsal --root output/public-freeze-rehearsal-20261206
```

Use `--train-only` on the runner to stop after sealing both rosters. A subsequent invocation resumes using the original fit receipts. Supply a fresh `--root` to recalculate every fit. The underlying equations, parameters, initialization, channel contract and expected evaluator identity are in each task’s `forecast-model.json`. To forecast a new event for the CSTR primary, pass that file via `--model` and a JSON object with exactly `time`, `initial`, and `supplied` via `--request`. The same entry point refuses a T2 forecast from the abstention receipt. Code and data checksums accompany each stage. No access to a blind split is required.

| Receipt | SHA-256 |
| --- | --- |
| Paired execution plan | `0b6af3882a801c8487857c7b94257b4205c89c788855f6939169c1d613d97c9c` |
| Both sealed rosters before validation | `6d9676c4d21847b93e53ab5219085c38cdc5a7f1bb3ad535fbb2fe5d181db05f` |
| CSTR-hard primary export | `f1edc56c4e265613f1f0323f9d726fde5372dfbce43ac4aa2fed5281ca839de2` |
| T2-easy abstention export | `0163da5a6f230d153dedb7a0dbfa998bc392440e533dcfa14845b99c1429cb88` |
| Paired summary | `240ce975c22543940b797df8a63a7e87440fe56fffb96bdb9425626b682a03ad` |
