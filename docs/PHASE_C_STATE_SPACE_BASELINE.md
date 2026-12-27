# An independent state-space baseline

26 December 2026 · Plan and qualification. The settings, the criteria and the code were
fixed and published in commit `5e80a518`, before the first fit on a benchmark packet.
The results below were added afterwards. The plan is unchanged, apart from a fuller
description of the invented development systems.

**Question.** How well can a model without any mechanism forecast from the same packets?
A discovered equation should be compared with a strong forecaster that has hidden
memory, not only with persistence or a linear filter. This baseline makes no scientific
claim. Its latent states have no meaning, and it cannot answer any clause.

## What it sees

One learner packet: the training rows, the channel roles and the value constraints. It
does not read the prompt, the required mechanisms, names or units. It opens no request,
no validation or test event and no custodian file. The model and its fitting are written
from scratch in NumPy and import nothing from the project; a test checks that.

## Model

    x = (s, z)      dx/dt = A x + B f(u) + c + W tanh(V [x, f(u)] + b)
    o = s + D z + E f(u) + G tanh(H [z, f(u)] + g)

- `o` has one scaled coordinate per output and `z` is the latent state, with 0, 1, 2 or 3
  components.
- **Starts are exact.** `s(0)` is set so that the forecast begins at the observed output
  for any parameters.
- **The hidden preparation is shared.** `z(0)` is one parameter vector for all events.
  There is no parameter for a single event.
- **The input is the piecewise-linear interpolant of its knots.** Every Runge-Kutta step
  lies inside one knot interval, so no step crosses a corner.
- An output can respond to an input at once, which an algebraic output needs.
- An output with a value constraint is a softplus function of its coordinate, so every
  forecast respects the constraint.
- `f(u)` holds each input twice, standardized and as an inverse hyperbolic sine. The
  second is nearly linear for a narrow command and logarithmic for a wide one.

The **linear model** is the same without the tanh layers, the link and the second input
feature: a time-invariant linear state-space model with exact starts and a shared hidden
start. It can break a value constraint and then fails the submission check.
**Persistence** repeats the observed start.

## Fitting and choice

The loss is the benchmark's error on open-loop rollouts, with a ridge penalty. A
nonlinear fit starts from the linear optimum of the same size. Levenberg-Marquardt works
with exact derivatives of the discrete rollout, first on a short horizon and then on
longer ones.

There are three sets of fitting events per packet: all 16 events, and each of the two
[registered halves](../configs/phase_c_expansion_grouped_halves.json). Inside each set:

1. Split its events into four folds by their delivered order. A fold holds whole events.
2. Fit every latent size on three folds from two random starts. Keep the start with the
   smaller **training** loss and forecast the omitted events.
3. Choose the size with the smallest mean error over the omitted events of all folds. A
   size that loses events ranks behind one that loses fewer. The choice is sealed.
4. Fit the chosen size on the whole set from four starts and keep the smallest training
   loss.
5. Forecast all 16 events. Halve the integration step until that changes an event by at
   most 0.001 SD. An event that diverges or never gets there is reported as failed.

The two halves are scored on their omitted events only, 8 and 7 per system, pooled with
equal weight per event. The scale is the SD of that half's own fitting events.

| Fixed setting | Value |
|---|---|
| Latent sizes | 0, 1, 2, 3 |
| Folds / starts per fold / starts of the final fit | 4 / 2 / 4 |
| Units of the tanh layers | 16 in the rates, 8 in the readout |
| Ridge | 1e-6 |
| Step while fitting | one per knot interval |
| Horizons and iteration limits, linear | 1/6: 15, 1/2: 10, whole: 40 |
| Horizons and iteration limits, nonlinear | 1/4: 20, 1/2: 20, whole: 60 |

The settings were fixed on five invented systems of the same size, 16 events of 601
samples, with the same kinds of command as the training events. Their laws and parameters
are made up, and no benchmark packet was read. **Three of them imitate motifs that also
occur in the benchmark:** an algebraic output that adapts, a transient that uses up a
hidden source, and two outputs that compete. The design has therefore profited from
knowing what kind of system to expect.
`python -m scripts.state_space_baseline.development` repeats the check.

| Invented system | Hidden states | State-space model: chosen size, error on omitted events (median event) | Linear model: chosen size, error |
|---|---|---|---|
| hardening spring, velocity hidden | 1 | 1, 0.00005 (0.000003) | 1, 0.088 |
| store with a hidden buffer | 1 | 1, 0.00004 (0.000008) | 1, 0.009 |
| algebraic output with a hidden integrator, command over two decades | 1 | 3, 0.027 (0.002) | 2, 0.35 |
| one transient that uses up a hidden source | 1 | 2, 0.0035 (0.0004) | 3, 0.26 |
| two competing outputs with hidden brakes, two commands | 2 | 2, 0.0006 (0.00007) | 2, 0.011 |

*Mean normalized squared error over the 16 events of a system, each omitted once in four
folds, 12 fitted events at a time. These are the data on which the settings were chosen,
so the errors are optimistic.*

## Criteria, fixed in advance

The baseline qualifies on a system if all of these hold for the nonlinear model:

1. **Complete.** Every planned fit has a record, and the chosen latent size lost no
   held-out event in any of the three fitting sets.
2. **Accurate.** Halving the step changes no issued forecast by more than 0.001 SD.
3. **Valid.** All 16 replays and all 15 omitted events pass the submission check.
4. **Fitted.** Its replay error with all 16 events is not above that of the linear model
   or of persistence.
5. **Repeatable.** A second run of the same fits gives identical files.

The errors on omitted events are reported for every method and decide nothing. If a
system fails a criterion, that is the result. The settings are not changed afterwards
under the same protocol name.

## Records

Every fit is one file with its loss, held-out errors and effort: iterations, rollouts
with and without derivatives, divergences, wall and processor time. `summary.csv` holds
coverage, errors, chosen sizes and the step check for all three methods, `effort.csv`
one row per fit. **Nothing falls back to another model.** Failures stay in the counts.

```bash
export PYTHONPATH="$PWD/src:$PWD" OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 \
  VECLIB_MAXIMUM_THREADS=1
python -m scripts.benchmark_expansion.package --output "$PACKETS"
python -m scripts.state_space_baseline.run fit --packets "$PACKETS" --output "$RUN" \
  --workers 6
python -m scripts.state_space_baseline.run report --packets "$PACKETS" --output "$RUN"
```

The nine packets need 1,944 fits, about seven processor hours at the speed measured on
the invented systems.

## Result of the qualification

The run used the code of `5e80a518`: 1,944 fits, 7.6 processor hours, 77 minutes with six
workers. Every fit ended with a finite loss. Inside the fits 3,613 trial rollouts diverged
and were rejected; they are part of the effort. No forecast used a fallback.

| System | Latent size: all events / half A / half B | State-space model, omitted events | Linear model, omitted events | Persistence, omitted events | State-space model, replay | Linear model, replay |
|---|---|---|---|---|---|---|
| A1 | 1 / 1 / 2 | **0.00015** | 0.095 | 1.3 | 0.0000027 | 0.067 |
| A2 | 3 / 2 / 2 | **0.000020** | 0.038 | 1.3 | 0.0000014 | 0.030 |
| A3 | 1 / 2 / 3 | **0.00025** | 0.0038 | 7.9 | 0.00000059 | 0.0028 |
| A4 | 1 / 1 / 1 | 0.27 | **0.24** | 1.2 | 0.014 | 0.20 |
| A5 | 1 / 1 / 1 | **0.000013** | 0.0032 | 1.4 | 0.0000016 | 0.0026 |
| A6 | 3 / 3 / 3 | **0.000017** | 0.0057 | 1.2 | 0.00000054 | 0.0049 |
| A7 | 3 / 3 / 3 | **0.00018** | 0.00077 | 1.5 | 0.00000023 | 0.00024 |
| A8 | 1 / 2 / 3 | **0.030** | withheld, 0 of 15 valid | 1.6 | 0.000039 | withheld, 2 of 16 valid |
| chemotaxis | 2 / 2 / 2 | **0.14** | withheld, 10 of 15 valid | 1.2 | 0.000023 | withheld, 13 of 16 valid |

*Mean normalized squared error. Omitted events: 8 and 7 per system from the two registered
halves, pooled, each scored with the scale of the half that was fitted. Replay: all 16
events with the model that was fitted on all of them. The linear model goes below zero on
the withheld systems and then fails the submission check. These are training events. No
validation, test or private event was opened.*

| Criterion | Result |
|---|---|
| 1. Complete | holds in all nine systems |
| 2. Accurate | holds; the largest effect of halving the step is 0.00097 SD |
| 3. Valid | holds; 16 of 16 replays and 15 of 15 omitted events in every system |
| 4. Fitted | holds in all nine systems |
| 5. Repeatable | holds; in a second complete run all 1,944 fits are equal, and all choices and forecasts are identical byte for byte. The files of the fits also hold their measured times, which differ and which the criterion should have excluded |

**The baseline qualifies on all nine systems.**

What this means for a comparison:

- **On six systems the omitted events are almost solved without any mechanism.** The error
  is at most 0.00025 in A1 to A3 and A5 to A7, and at most 0.0018 for the runs with a new
  start alone. A small forecast error on these events is therefore no evidence of
  discovery, and differences between accurate methods there are differences between tiny
  numbers.
- **A4, A8 and chemotaxis leave room**, and the errors sit in a few events: the periodic
  commands of A4, the held or early contact changes of A8, and the removal of the
  attractant in chemotaxis.
- **Behaviour is no evidence either.** On its replay of all 16 events this model agrees
  with 23 of the 25 behaviour checks, and the linear model with 19. The two that it misses
  read the first response to a contact change in A8, which is below 0.01 SD.
- **In A4 the fitting is the likely limit rather than the model class.** The four final
  fits end with losses from 0.015 to 0.10, so the starts do not reach the same optimum,
  and the single step per interval used while fitting is wrong by up to 0.065 SD there. A
  later protocol could refine that step and use more starts. It would need a new name,
  since these data have now been seen.

## What it will not show

- Good forecasts do not identify a mechanism, and the chosen latent size is not a count
  of physical states.
- Nine clean packets say nothing about noise, sparse readings or other names. The other
  conditions of the run grid need their own decision.
- The budget is this protocol's own. A comparison with another method needs a common
  budget, agreed before it starts.
