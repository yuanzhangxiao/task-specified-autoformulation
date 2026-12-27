# An independent state-space baseline

26 December 2026 · Plan and qualification. The settings, the criteria and the code were
fixed and published in commit `5e80a518`, before the first fit on a benchmark packet.
The results were added afterwards. The plan is unchanged, apart from a fuller
description of the invented development systems.

27 December 2026 · One published count was wrong and is corrected, two statements are
withdrawn, and tables are added that explain the errors. All of it uses the same sealed
fits. See [Corrections and diagnostics](#corrections-and-diagnostics-27-december-2026).

**Question.** How well can a model forecast from the same packets if it is trained
without the mechanism clauses? A discovered equation should be compared with a strong
forecaster that has hidden memory, not only with persistence or a linear filter. This
baseline makes no scientific claim. Its latent states have no meaning, and it cannot
answer any clause. It is not a model without any mechanism either: it can represent
feedback, memory and saturation, and three of the invented systems on which its settings
were chosen imitate motifs of the benchmark.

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
5. **Repeatable.** A second run of the same fits gives identical files. (Measured times
   can never repeat. A later plan has to exclude them in the rule itself: every field is
   equal except `seconds` and `cpu_seconds`.)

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

## Registered result of the qualification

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

"Valid" means that a forecast respects the constraint that its task states. It does not
mean that every value is physically possible: one omitted event and one replay of
chemotaxis predict a fraction above one (see below).

What this means for a comparison:

- **On six systems the omitted events are almost solved by a model that was trained
  without the mechanism clauses.** The error is at most 0.00025 in A1 to A3 and A5 to A7,
  and at most 0.0018 for the runs with a new start alone. A small forecast error on these
  events is therefore no evidence of discovery, and differences between accurate methods
  there are differences between tiny numbers.
- **A4, A8 and chemotaxis leave room**, and the errors sit in a few events: the periodic
  commands of A4, the held or early contact changes of A8, and the removal of the
  attractant in chemotaxis.
- **Agreement in behaviour does not identify a mechanism either.** On its replay of all 16
  events this model agrees with 23 of the 25 behaviour checks. Accurate forecasts and
  right behaviour are evidence about predictions. The equations, the withheld
  consequences and events beyond the fitted range have to separate the methods.

## Corrections and diagnostics, 27 December 2026

An independent review found one error in the published result and two statements that
went too far. The tables below were made from the same sealed fits and forecasts by
`python -m scripts.state_space_baseline.diagnose`. They change no registered number,
no choice and no forecast.

### Behaviour, with validity first

The behaviour count of 26 December read the curves without checking them. Linear
forecasts of A8 and chemotaxis go below zero, and such a curve is no evidence, even if
its shape looks right. Every method is read with the same assumed numerical error of
0.001 SD.

| Replay of all 16 events, 25 contrasts | Agrees | Differs | Fails | Unavailable |
|---|---|---|---|---|
| State-space model | 23 | 0 | 2 | 0 |
| Linear model, as published on 26 December | 19 | 3 | 3 | 0 |
| **Linear model, corrected** | **16** | **1** | **0** | **8** |
| Persistence | 0 | 0 | 25 | 0 |

**The exact curves reach 23 as well, and no replay can reach more.** The true differences
behind the two early readings of A8 are as small as the assumed error. The exact curves
leave these two open, and an agreement there needs a better stated accuracy. The
state-space model misses both clearly. Its first two differences after a rise of contacts
are −0.043 and −0.030 SD. The true ones are +0.0006 and +0.0039 SD. Halving the step
changes them by less than 0.000002 SD, so this is not numerical noise. The six contrasts
about an old level agree as well if they are read from the run's own level instead of the
difference to the undisturbed run.

### Behaviour on omitted events

For 18 of the 25 contrasts every run except the undisturbed one was omitted from the same
fit. The other seven compare runs that the two halves separate: the order of two starts
in A1 to A6, and the growing effect in A8. No run is replaced by another. The scale is the
SD of the fitted half.

| Omitted events, 18 contrasts | Agrees | Differs | Fails | Unavailable | Not testable |
|---|---|---|---|---|---|
| State-space model | 14 | 1 | 2 | 0 | 1 |
| Linear model | 9 | 1 | 0 | 7 | 1 |
| Persistence | 0 | 0 | 17 | 0 | 1 |

*In A7 the true reversal after a change of the left start is 0.0491 SD of its half, below
the limit of 0.05, so it cannot be tested there. On the same 17 contrasts the replay of
the state-space model agrees with 16. The checks share runs and are not independent.*

A label alone hides how large a miss is:

| Contrast on omitted events | True | State-space model | Label |
|---|---|---|---|
| A8, second early reading over the first | 6.70 | 1.05 | fails |
| chemotaxis, back within 0.05 SD of the old level | after 221 s | never | fails |
| chemotaxis, overshoot after removal | 4.57 SD | 10.8 SD | differs |
| chemotaxis, share of the drop undone | 1.00 | 0.77 | agrees |
| A7, right percept after its own start changes | 0.054 SD | 0.101 SD | agrees |

### Where the error sits

| System | Mean | Median event | Worst event | Its error | Its share of the sum | Mean of the other 14 |
|---|---|---|---|---|---|---|
| A1 | 0.00015 | 0.000044 | `train_03` | 0.0013 | 59% | 0.000065 |
| A2 | 0.000020 | 0.0000027 | `train_10` | 0.00019 | 64% | 0.0000076 |
| A3 | 0.00025 | 0.0000056 | `train_11` | 0.0020 | 54% | 0.00012 |
| A4 | **0.27** | 0.098 | `train_03` | **2.1** | 52% | 0.14 |
| A5 | 0.000013 | 0.0000072 | `train_10` | 0.000055 | 29% | 0.0000095 |
| A6 | 0.000017 | 0.0000051 | `train_16` | 0.000072 | 28% | 0.000013 |
| A7 | 0.00018 | 0.00013 | `train_02` | 0.00064 | 23% | 0.00015 |
| A8 | **0.030** | 0.0070 | `train_10` | **0.12** | 27% | 0.024 |
| chemotaxis | **0.14** | 0.032 | `train_10` | **0.90** | 43% | 0.086 |

*State-space model, 15 omitted events per system, mean normalized squared error. The
official mean keeps every event.*

The mean over the nine systems is 0.0493, the median system has 0.00018, and the mean over
the seven equation families is 0.0439. A4, A8 and chemotaxis hold 99.86% of the summed
error. One mean over all systems therefore speaks about three of them. Report the systems,
the families and the worst events beside it.

### Values that cannot exist

The measured activity in chemotaxis is a fraction. The task can only state that it is
positive. After the attractant is removed (`train_10`), the omitted forecast reaches 1.92
and stays above one for 43 samples. The replay reaches 1.007, for 24 samples. The true
maximum is 0.99996. Under the registered rules 135 of 135 omitted events and 144 of 144
replays stay valid. With a largest value of one, 134 and 143 would. Infections in A8 stay
in their range. The suite now declares the largest possible values and counts such
forecasts beside the valid ones, without changing a score.

### A4

The state-space model has the smaller error on 8 of the 15 omitted events and loses the
mean, 0.272 against 0.244. One event carries 52% of its loss. Without it the means would be
0.141 and 0.192.

That event is `train_03`, a command that repeats every 16 time units. The measured
nutrient has a shallow minimum of about 14.6 and a deep one of about 0.38 in turn. The
model that was fitted on all events reproduces this alternation. The omitted forecast
goes deep every time, to between 0.17 and 0.06. The model class can therefore express the
pattern. **Whether the missing events, the chosen size or the optimization cause the miss
is open.** The statement of 26 December that the fitting is the likely limit is withdrawn.

### Starts and steps

| System | Objective of the best and of the worst final start, by fitting set (all / A / B) |
|---|---|
| A4 | 0.015 to 0.10 / 0.019 to 0.12 / 0.0025 to 0.068 |
| A8 | 0.000071 to 0.77 / 0.00010 to 0.0042 / 0.000068 to 0.025 |
| chemotaxis | 0.00012 to 0.039 / 0.000060 to 0.0016 / 0.00012 to 0.018 |
| the other six | the worst start is never above 0.00036 |

The three systems with large errors are also those where the result depends most on the
random start. In A4, half A, only one of four starts comes below 0.11.

While fitting, one Runge-Kutta step spans a knot interval. The largest error of that step
is 0.065 SD, on an *omitted* event of A4 (`train_14`, half B). It is no evidence about the
choice of a model. With 16 steps per interval the objectives of all 108 final nonlinear
fits, computed on their own fitting events, keep the issued start on top in all 27 sets.
An independent integration in the review gives the same objectives within 0.04%. For the
linear model one of 27 sets changes its order, among four starts that are equal to 15
digits. Finer steps *during* the optimization could still lead to other solutions.

### Processor time

| | State-space model | Linear model | Both |
|---|---|---|---|
| Fits, as recorded in `effort.csv` | 6.47 h | 0.98 h | 7.45 h |
| Largest fitting set (A7, all events; A7, all events) | 20.0 min | 3.6 min | 23.6 min |
| Same fits in the second complete run | 7.22 h | 1.07 h | 8.29 h |
| Largest fitting set of the second run | 21.6 min | 3.9 min | 25.5 min |

The 7.6 hours are the whole command (7.63 h). The fits take 7.45 h of it. Forecasts of
held-out events with finer steps take about 0.1 h, the final forecasts with their step
checks 0.02 h, and reading files and starting Python the rest.

**The same fits cost 11% more in the second run, and between 3% and 28% more in single
fitting sets.** This computer has three kinds of processor cores, and other work ran beside
the fits. One fixed fit on an invented system shows how far this can go. It took between
15.5 and 21.7 processor seconds at normal, low or utility priority, and between 33 and 66
seconds as a background job, each time with the same parameters to the last bit. A limit
in processor minutes can therefore be kept in one run and broken in the next one by
identical work. `python -m scripts.state_space_baseline.reference_job` times this fit, so
that minutes from different runs can be compared.

### The models for a later comparison

`configs/phase_c_expansion_state_space_models.csv` lists the 18 fits on all 16 training
events, nine per model, with their digests. `python -m scripts.state_space_baseline.issue`
forecasts new requests with these fits and stops if one of them is another file. It also
stops if the run was made by other code, with other halves or packets, if a request is
missing, or if the requests have another clock than the training runs. The model knows
time only as a share of the run, so a longer run would be stretched.

## What it will not show

- Good forecasts do not identify a mechanism, and the chosen latent size is not a count
  of physical states.
- Nine clean packets say nothing about noise, sparse readings or other names. The other
  conditions of the run grid need their own decision.
- The budget is this protocol's own. A comparison with another method needs a common
  budget, agreed before it starts. `docs/PHASE_C_EXPANSION_VALIDATION_PLAN.md` proposes
  one.
- A study of finer steps or more starts would need its own name and the same rules for
  every system. These omitted events have been seen and cannot select anything any more.
