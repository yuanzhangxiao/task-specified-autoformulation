# Does selection by unseen commands transfer to a stricter split?

20 December 2026 · Training-only development replication

The [first nested comparison](PHASE_C_ORION_NESTED.md) withheld entire events. Two events in different folds could still have the same command and different measured starts. This replication uses the [strict command split](PHASE_C_COMMAND_EXTRAPOLATION.md). It keeps duplicate inputs together and groups similar inputs, which can put an entire class of commands outside a fit.

## What was fixed before scoring

The study uses all eight supplied public packets from the previous input-group study. The constructor checks the public mechanism, input permissions, output domain and training evidence separately in each fitting complement. It considers a signed scalar response with one supplied input, common preparation, measured output start, linearly interpolated commands and required memory, persistent coupling and nonlinear feedback. No packet name, channel, event identifier or fold number selects an equation. All other graphs are outside this comparison and remain untouched.

The eligible candidates are the same cubic feedback model (v3) and bounded cycle (v4). Each outer model is the existing qualified stable endpoint for **exactly** that fitting complement. The checker verifies hashes of the rows, code, runtime, individual fitting checkpoints, optimizer history and the model re-exported from that history. It does not restart a missing outer fit. No official validation, test or private generator is used.

### How the commands are split

- The outer assignment is the original strict four-way split. It compares piecewise-linear commands on their union of time knots, after normalizing duration per event. It can group commands executed at different speeds.
- Inside a fitting set the [original three-block assignment](PHASE_C_ORION_NESTED.md) preserves relative durations, discounts redundant knots and orders distinct changing commands by variation, energy, excursion and geometry. It distributes adjacent commands to different blocks. Every completely flat input remains in all inner fits.
- When no completely flat event remains, the same three-block rule runs with zero anchors. No artificial trajectory is introduced. On **each** fitting subset a whole constant event with at least three prominent alternating extrema qualifies the original solver. Otherwise the existing segment detector requires at least three internal extrema within one exactly constant interval of at least five samples, at the same prominence of 0.25 fitting SD. The solver fits complete trajectories, including the input changes, without resetting the hidden states at the interval boundary. Transient ringing can satisfy this screen.
- Each inner fit is cold. It derives scales, orientation, preparation and initial-state evidence from its own fitting rows. Both families retain their original search budgets. Only exact equality of the entire canonicalized numerical fitting problem permits computation sharing. The two prompts retain distinct evidence and receipts.

### How one graph is chosen

Freeze every inner forecast first. For each family, average the squared errors after the initial observation in each omitted inner event, divided by the pooled target variance in that inner fitting set. Average event scores within each distinct command and then give each command equal weight. The family with lower complete mean wins. Break exact ties by training risk, then v3. Training risk sums the free fitting NMSE, a command-rescaling sensitivity penalty and a sustained-amplitude penalty. It remains the criterion for selecting the endpoint **within** each family.

A family must have a qualified outer model and complete inner predictions to win the nested comparison. If there are too few commands, an inner subset lacks a witness or neither family supplies complete predictions, record fallback to the qualified model with least training risk. If neither qualified, abstain. A missing or altered receipt is an error. Record how many single-command deletions flip the choice as a diagnostic only.

Lock all choices before constructing any omitted-event prediction requests. Lock all curves before scoring. Use a single model for each fold, with exactly the same equations and coefficients for every omitted event. Report post-initial event NMSE normalized by the outer fitting population variance, then weight events equally. Check the issued curves against a separate adaptive DOP853 integration with the same command corners. The integration check does not change a decision.

## Running the replication

The API is `from scripts.orion_grouped.design import design` followed by `plan, work = design(rows)`. It returns the existing nested plan and canonical inner tasks. Insufficient command or oscillation evidence raises `ValueError`. The caller must check the public contract before using this numerical routine. `evidence(rows)` in the same module returns `whole`, `segment` or `None` on an admissible numerical input set.

Supply the original eight public packet directories as positional arguments. Use the two original training directories produced by the [command experiment](PHASE_C_COMMAND_EXTRAPOLATION.md), including the supplement. Start with a separate destination and repeat the same commands to resume. No previously scored file is an input.

```bash
set -eu
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
B=output/automatic-construction-20261220
D=output/orion-grouped-20261220
python -m scripts.orion_grouped.cold --root "$D/cold" --workers 2 \
    --parent "$B/schedule-extrapolation" "$@"
for stage in inner select freeze score
do
    python -m scripts.orion_grouped.panel "$stage" --root "$D/panel" \
        --inner "$D/cold" --parent "$B/schedule-extrapolation" \
        --supplement "$B/plateau-supplement" "$@"
done
```

`cold/plan.json` gives eligibility and assignments. `panel/inner.json`, `decisions.json`, `predictions.json` and `scores.json` in the panel directory bind the stages in order. Numerical failure leaves the event visible. A policy mean requires complete coverage.

The experiment is retrospective. The roster came from earlier successes, both families were designed during development on this system, and the segment detector responds to the absence of whole constant events. The strict split is a different evaluation of the same training records. It is insufficient to establish an advantage on new systems or to certify the internal mechanism.

## Results

**Keep the training-risk comparator as the default of these two rules.** On the earlier event split, nested selection reduced mean NMSE from 0.698 to 0.415. On the strict command split, it increased the mean by 27.8%. Fixed v4 matched the risk rule in this comparison. These few folds do not justify a general claim that one family wins.

Two of eight prompts qualified in all four complements. The other 24 fitting subsets remained outside this comparison. The two descriptions have identical numerical inputs, targets and forecasts. The table counts the 16 distinct events once. All four policies predicted 16 of 16 under each description. There were no substitutions, abstentions or inner evidence failures.

| Policy | Mean NMSE | Median | Worst |
|---|---:|---:|---:|
| Cubic feedback, v3 | 0.67519 | 0.36799 | **2.37317** |
| Bounded cycle, v4 | **0.50177** | **0.13486** | 2.85624 |
| Lower training risk | **0.50177** | **0.13486** | 2.85624 |
| Lower inner prediction error | 0.64140 | 0.26409 | 2.85624 |

Every row below uses 12 fitting events and four omitted events. Slash-separated pairs list v3 first and v4 second. The third and fourth columns determine the choices. The last column was evaluated after locking them.

| Omitted group | Inner witness | Risk v3 / v4 | Inner NMSE v3 / v4 | Risk pick | Nested pick | Omitted NMSE v3 / v4 |
|---|---|---:|---:|---|---|---:|
| 0 | Flat segments | 0.1102 / 0.0617 | 0.8289 / 0.6033 | v4 | v4 | 0.29668 / **0.05160** |
| 1 | Whole events | 0.0659 / 0.0435 | 0.5434 / 0.3018 | v4 | v4 | **0.94921** / 1.14222 |
| 2 | Whole events | 0.0957 / 0.0656 | 0.6983 / 0.7861 | v4 | v3 | 1.11093 / **0.55241** |
| 3 | Whole events | 0.1002 / 0.0554 | 1.0728 / 0.7531 | v4 | v4 | 0.34395 / **0.26084** |

The only switch lost on all four group-2 events. The other 12 forecasts were identical across the selectors. In group 1 both rules missed the lower-error family. None of the 39 single-command deletions changed an inner decision. This stability measures the influence of one observed command. It cannot detect how the fitted dynamics will generalize to an unseen region of command space. Group 0 shows a practical use for flat segments. The detector allowed both families to run when all completely constant commands were absent. Both rules chose the stronger endpoint there.

Only three of the eight distinct outer endpoints had their optimizer convergence flag set. The bounded endpoint for group 1 and both endpoints for groups 2 and 3 lacked that flag. Thus these are comparisons of the achieved endpoints under fixed budgets. The gap cannot be attributed to the equation families alone.

### Cost and verification

The replicated numerical problems required 12 pairs of cold fits, including three pairs qualified solely from segments. The search recorded 53,223 v3 and 87,936 v4 optimizer evaluations in 50 minutes 46 seconds with two workers. These are additional to the common outer fits. Independent DOP853 replay agreed within 7.23e-7 fitting SD on 78 distinct inner forecasts and 7.38e-7 fitting SD on the outer forecasts. Recomputing all 128 policy-event errors across the two presentations changed no NMSE by more than 4.45e-16. The study checks integration and ranking reproducibility. It does not certify optimality of the fitted parameters.

| Stage | Content digest |
|---|---|
| Predeclared protocol file (SHA-256) | `4202f82da58146cb3bc09b0380e2b830ad1d82b1e6d9475fd9077a0956643b74` |
| Cold fits | `2edd4934407755c49d39c1471501911aced7e761dd55415fa41aaaa3a5b9ee2c` |
| Inner curves | `37b867cd3d483cca526136435bd5a4a38a6c820c9a224e498c273c39e61fad6a` |
| Choices | `337098b4dc0bdd9116a29f8b92a9562660b1dadc0eae2c28277a981c5a19e0dd` |
| Outer curves | `1f53b550ba61c453616e1e30e0a5c9db4a3488e1f583e787e3622b22c4da7602` |
| Scores | `101d2409f5b12a98442697dddd9f10a0ea2ad774128db393797bac4f8bf44541` |

The local study directory contains `selection.pdf` with the decision comparison and all omitted trajectories, plus `audit.json`. Generated artifacts stay outside Git.
