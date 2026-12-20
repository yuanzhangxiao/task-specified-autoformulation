# Numerical recovery and design coverage in one feedback graph

## Prespecified development control

Keep the public bounded activation and lagged inhibitor ODE (v4) fixed. The
question is whether its earlier fit was adequate and how much information a
subset of the training commands provides. Earlier development results motivated
this question. This exercise reuses the public training events. It cannot serve
as an independent generalization study.

Start with all events, then the same four conventional and four input-group
complements. Use the signed feedback gate, measured initial output, shared
hidden preparation, subset normalization, original coefficient box and decay
rule, complete unforced waveform objective and pathway, mesh and stress checks
from v4. Give each event equal weight, excluding its supplied start. Units are
squared fitting-set output standard deviations including starts.

1. Authenticate the historical stable endpoint and all its fitting receipts.
   Keep this endpoint as an option and continue it for up to 360 objective calls.
2. Give two local and four independent starts **each** the same 360-call cap
   on the same factor-two RK4 grid with exact discrete sensitivities. For each
   start screen 24 seeded proposals on that grid. Two pools perturb the parent
   at different scales. Four use the generic slow and fast v4 starting regimes
   with both input directions, free of learned coefficients. Perturb shared
   rates multiplicatively, other coordinates additively and infer initial
   activation and follower from the subset for half the independent proposals.
   For screening only solve the box-constrained linear bias and amplitude
   subproblem exactly. During each subsequent refinement fit every free
   coefficient jointly. Preserve failed trials and report screening separately.
3. Compare the original, continuation alone, continuation plus local starts,
   and all starts. Require certified training NMSE no higher than the original,
   then minimize original risk (training NMSE plus command perturbation and
   sustained-range penalties), original first on ties. Report the unrestricted
   minimum certified training NMSE separately. Seal all clean qualified curves
   including alternatives before scoring. Describe variation in predictions
   among fits within 5% of the best training NMSE. Use a separate DOP853
   integration with the same input corners to check accuracy.
4. **Diagnostic only, after forecast lock.** Transport the full-data qualified
   minimum-NMSE endpoint into each subset chart. Verify its pre-projection
   conjugacy on retained commands, report clipping and decay changes, then
   measure the feasible starting loss and a single matched 360-call refinement
   on those same retained rows. No omitted predictions from either informed
   point. Neither can affect clean choices or count as recovery.
5. Report per-event, mean, median and maximum post-start errors for each split
   and gaps on the fitting objective. Distinguish availability of a better
   feasible point from success of the training-only search. A low training
   loss and large forecast disagreement are evidence of ambiguity over the
   sampled solutions. They do not establish structural nonidentifiability.
   Failure to find an improvement provides no global optimum certificate.

## Reproduction

Run from the project checkout in the same numerical environment as the v4
archive. The fitting script regenerates both partitions and verifies each
parent history, model export, training hash and command design. An assignment
must satisfy the general public feedback contract and show sustained extrema
on a whole command or a constant segment. The explicit packet path below
specifies the requested study cohort only.

```bash
set -euo pipefail
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
ROOT=output/orion-identify-20261220
X=output/automatic-construction-20261220
PUBLIC=artifacts/phase-c-development-final-v2/public/phase_c_alien_device_unknown_device_mechanism_canonical_functional_hard_reset_v1
for STAGE in fit issue diagnose score verify; do
  .venv/bin/python -m scripts.orion_identify.run "$STAGE" \
    --public "$PUBLIC" --v4 output/orion-cycles-20261220/panel \
    --grouped "$X/schedule-extrapolation" --segments "$X/plateau-supplement" \
    --root "$ROOT/panel" --workers 3
done
```

The full solution uses all 16 training records. Each omitted-event fit uses
its own 12 retained records and the historical v4 model derived from those
records. The exact bias and amplitude screen follows from
`dy/ds = bias + amplitude * f(s) - output_rate * y`, since the hidden loop
does not consume y. With all other parameters fixed, the two columns of
the unforced shooting Jacobian are the exact discrete design. Test the
unconstrained optimum and, when necessary, all four bounded edges. Start
one free refinement from the best screened seed in each pool. No waveform
samples after the initial reading are available to prediction.

`fit` checkpoints one slot at a time. `issue` reconstitutes every clean
choice and seals all eligible predictions. `diagnose` first reproduces those
forecasts and verifies the seal. It receives the full-data endpoint only
after that check, and its workers receive retained training rows only.
`score` compares the already issued curves and writes a report for each fit.
`verify` repeats the checks and recreates all reported values without
replacement. Rerunning a stage with the same root reuses matching receipts.
Training-only risk and waveform errors use distinct replay grids. A small
nonzero difference can be numerical. The supplemental projected gradient
is the infinity norm of the change under one projected negative-gradient
step on half the factor-two loss in unit-box coordinates, excluding a
pinned decay. It helps diagnose incomplete optimization. The earlier
optimizer status refers to its own termination test.

Each history carries objective calls, screening trials, failure dispositions
and calibrated readout coefficients. Probe predictions and replay checks
are additional work. The historical campaign is sunk cost. Each new slot
has the same refinement cap. The portfolios have different total budgets,
and the original and diagnostic starts incur no proposal screen.

For numerical interpretation before opening any scores, define a material
informed witness as one feasible point improving on **every** clean point
by more than 0.00001 on each of the factor-two optimizer grid, fine replay,
and independently stepped DOP853 integration. Report the smallest of those
three improvements for the strongest such witness. This conservative
descriptive threshold is not a confidence level. The replay uses a shared
field definition, with a separate integrator split at each input corner.
Nearest command distances use relative time, normalized by retained command
scale, and require equal durations as well for exact repeats. The distance
never enters fitting or selection.

## Results on the public development packet

**The extra optimization finds better fitted coefficients in several
complements. The main omitted-command failure persists.** Keep this as a
diagnostic. The stress-protected restart portfolio degraded grouped forecasts.

| Clean procedure | Ordinary mean | Median | Worst | Grouped mean | Median | Worst |
|---|---:|---:|---:|---:|---:|---:|
| Historical v4 | 0.39611 | 0.12575 | 2.55109 | 0.50177 | 0.13486 | 2.85624 |
| Continue historical fit | 0.39563 | 0.12575 | 2.54971 | 0.50343 | 0.13486 | 2.85037 |
| Also perturb locally | 0.38479 | 0.09629 | 2.54967 | 0.57954 | 0.18192 | 2.85028 |
| Include independent restarts | 0.39382 | 0.12391 | 2.54967 | 0.57954 | 0.18192 | 2.85028 |
| Select by training NMSE alone | 0.38445 | 0.12391 | 2.54967 | 0.61536 | 0.28448 | 2.85028 |

Every row covers 16/16 events in each split. The two splits share the same 16
records. The panels are dependent and are not 32 independent trials.

### All 16 calibration events

The historical value of 0.06203958 is reproducible. Direct continuation and
both local perturbations agree to better than 0.00000001. The best fit
reached the bounds on the memory-dependent tilt and the memory modulation
of the follower input. Its dimensionless projected gradient was 0.0000154.
The four independent trials reached 0.06903 (terminated), 0.09168 and 0.11445
(budget-limited), and one failed mesh agreement. This is evidence for one
persistent local optimum. It does not prove an irreducible error of 0.06204.
The largest residuals in the all-event fit are on train_011 (0.25513),
train_012 (0.19149) and train_005 (0.13894). Together they account for 59%
of the sum of normalized losses.

### What the control isolates

Each row below uses exactly the same 12 retained events across columns.
Original, selected and minimum columns report fine-grid fitting NMSE. Selected
uses the expanded portfolio and its risk check. The two informed columns are
fitting diagnostics only. The last two columns report the mean omitted-event
NMSE of the historical and expanded ordinary or grouped forecasts.

| Assignment | Original | Selected | Min clean | Full projected | Full refined | Omitted original | Omitted selected |
|---|---:|---:|---:|---:|---:|---:|---:|
| Event 0 | 0.03703 | 0.03703 | 0.02385 | 0.03747 | 0.01947 | 0.28895 | 0.28895 |
| Event 1 | 0.04049 | 0.04049 | 0.04049 | 0.07173 | mesh fail | 0.96043 | 0.95849 |
| Event 2 | 0.05645 | 0.04448 | 0.04444 | 0.06408 | 0.04444 | 0.22692 | 0.26303 |
| Event 3 | 0.09865 | 0.06513 | 0.06513 | 0.07705 | 0.06513 | 0.10813 | 0.06479 |
| Group 0 | 0.06127 | 0.06127 | 0.06127 | 0.07214 | 0.06127 | 0.05160 | 0.05160 |
| Group 1 | 0.04233 | 0.04174 | 0.04174 | 0.07288 | 0.04352 | 1.14222 | 1.15160 |
| Group 2 | 0.05225 | 0.02902 | 0.02902 | 0.06574 | 0.02902 | 0.55241 | 0.85596 |
| Group 3 | 0.02929 | 0.02919 | 0.02450 | 0.04030 | 0.01734 | 0.26084 | 0.25899 |

- **Numerical gap.** Only event 0 and group 3 had a projected or refined
  full-informed point beating every clean point materially on all three
  grids. The smallest verified reductions were 0.004380 and 0.007163.
  These are constructive gaps in the sampled waveform losses. They do not
  measure a loss achievable by a clean forecast procedure. Their refined
  risks, 0.10908 and 0.08198, were higher than the clean risk choices at
  0.05033 and 0.05311. A better waveform solution need not be more robust.
- **Coverage and timing.** Both assignments containing train_002 have
  full-informed projected fitting errors above 0.071 despite clean errors
  below 0.042. The same graph can follow the negative pulse when calibrated
  jointly, with in-sample NMSE 0.03168 (0.03632 and 0.03615 in the respective
  complement units). Yet the fitting objectives favor other responses. After
  deleting the pulse with three other events, all three near-best conventional
  fits agree within 0.00135 fitting SD RMS and all miss badly. Across six
  near-best grouped fits, the maximum pairwise spread is 0.0908 SD and all
  miss badly. In both, paired starts identify the same physical output decay
  of 0.114225. The selected global maxima precede the observed one by 18.1
  and 16.3 time units. In oscillatory systems a global extremum can also
  switch cycles. The largest miss is visible over much of the waveform.
  This points to extrapolation under these data and equations. It does not
  separate missing coverage from an inadequate inductive assumption.
- **Training gains can reverse.** In event 3 a restarted point improved both
  fitting and omission. In group 2, training error dropped 44% and risk
  fell from 0.06560 to 0.03431. Omitted train_008 worsened from 1.61 to
  2.55. Even the two locally recovered group 2 fits disagree by less than
  0.001 SD RMS on all four omitted trajectories. Agreement among sampled
  fits is insufficient protection against a shared error.

### Verification and files

Before projection the full-data trajectory transport agreed within
6.53e-9 retained SD. Five complements required clipping the follower
modulation after the time-unit change. Other decay pinning shifts were
roundoff scale. The informed event 1 refinement failed the original mesh
test and remains excluded. Across the clean trials, 51/63 new endpoints
qualified. Six failed cross-grid agreement and six failed the fit-to-fine
replay check. Counting nine historical fits as well, 27/60 qualified
endpoints report local optimizer termination. Some have substantial projected
gradients despite meeting the solver's termination condition.

The clean budget used 15,196 objective calls and 1,296 screening calls
beyond the original 72,905 evaluations. The diagnostic took 1,368 more.
The maximum DOP853 discrepancy was 5.31e-6 fitting SD across 60 clean
training points, 4.33e-6 on all 212 clean alternative forecasts and 1.64e-6
across the 15 qualified informed training checks. A second replay reproduced
the same report digest.

Under `output/orion-identify-20261220/panel`, the forecast digest was
`d9256bb090a1a03cd0c7505d48d02c7db60289d66b83064ab1712248aefbdcdb`.
The diagnostic receipt was
`67f3e64fe662d4b1c84b8f6f558c186e835f12a03cf6abbf8b001b287d24c089`.
The verified `reports/scores.json` digest was
`20ab62d9c3459cc1e78f8ce055f3c512c1b6a2f5546d69a553aab90ba032788f`.
Each `reports/<assignment>/audit.json` contains individual losses, timing,
eligibility and numerical checks. Render the companion figure with
`.venv/bin/python -m scripts.orion_identify.figure --root "$ROOT/panel" --public "$PUBLIC"`.
