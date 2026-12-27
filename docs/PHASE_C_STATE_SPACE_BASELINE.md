# An independent state-space baseline

26 December 2026 · Plan. The settings, the criteria and the code are fixed by the commit
that adds this file, before the first fit on a benchmark packet.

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
samples. They share no law, schedule file or parameter with the benchmark.
`python -m scripts.state_space_baseline.development` repeats that check.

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

## What it will not show

- Good forecasts do not identify a mechanism, and the chosen latent size is not a count
  of physical states.
- Nine clean packets say nothing about noise, sparse readings or other names. The other
  conditions of the run grid need their own decision.
- The budget is this protocol's own. A comparison with another method needs a common
  budget, agreed before it starts.
