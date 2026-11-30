# Does a basal insulin equilibrium improve T2-easy forecasts?

The previous recovery equation could drive fasting insulin nearly to zero. Write
its stimulation function as \(h(t)\) and its positive insulin time constant as
\(\tau_I\). The revision changes one term.

| Family | Insulin equation |
| --- | --- |
| Parent | \(\tau_I\dot I=\max(0,h(t))-I\) |
| Basal | \(\tau_I\dot I=\max(B,h(t))-I\) |

Each simulation starts at the event's observed \(I(0)\). When \(h\le B\), insulin
approaches \(B\) exponentially from either side. Each fit of the revised family
estimates one additional shared scalar, \(B\), from the median of the final-hour
time averages of its no-meal, no-infusion fitting events. Five such events gave
\(B=25.5871\) pmol/L for the full training fit.

## Paired experiment

Codex proposed this revision after inspecting the previous fasting error. The
experiment config fixes these two families. The runtime estimates \(B\), fits
coefficients and selects starts within each family. The 20B proposer had zero calls.

Both families used the same three optimizer starts, a cap of 1,200 residual
evaluations per start, and the same three-target fitting objective. Within the
16 training events, each internal forecast used eight fitting events, four
events to select a start and four others for assessment. The rotations assessed
each event once per family. The selection score weighted whole-event NMSE,
insulin peak timing, peak rise, final-hour change and fasting error equally
after normalization. Each family then used all 16 training events to refit
and choose one endpoint. All eight official validation forecasts were saved
before scoring. The benchmark test split remained unopened.

| Mean error on official validation | Refitted parent | Basal model |
| --- | ---: | ---: |
| Three-target trajectory NMSE, four events | 0.01923 | 0.01561 |
| Fasting insulin MAE, three events with a fasting interval (pmol/L) | 4.40 | 0.11 |
| No-meal insulin RMSE, one event (pmol/L) | 5.10 | 0.54 |
| Time to dominant insulin peak, three meal events (min) | 23.00 | 22.33 |
| Post-meal peak rise MAE (pmol/L) | 19.35 | 17.18 |
| Final-hour insulin change MAE, three meal events (pmol/L) | 8.14 | 11.15 |

Three-target NMSE improved on each of the four events. The final insulin on the
no-meal control was 25.60 observed, 20.26 for the refitted parent and 25.59 for
the basal model. On the two single meals the basal model peaked 15 and 16 minutes
early. On the split meal it peaked 36 minutes late. Internal held-out events also
favored the revision on NMSE (0.04338 to 0.02850) and fasting MAE (15.70 to
0.40 pmol/L). All four official schedules had zero administered insulin. These
four events have appeared in earlier development comparisons.

## Which changes come from the equation?

Switching on basal production at the fitted parent's coefficients reduced the
five training fasting controls' mean insulin RMSE from 6.41 to 1.36 pmol/L.
Refitting the revised equation brought it to 1.10. This replay holds the observed
initial values, stimulation inputs and integrator fixed. It separates the change
in the insulin equation from the gain available by adjusting other coefficients.

The same equation makes a testable prediction about recovery. Integrating
\(\tau_I\dot I+I\ge B\) gives

\[
I(t)\ge B+(I(t_0)-B)e^{-(t-t_0)/\tau_I}\ge\min\{I(t_0),B\}.
\]

In training event `train_009`, insulin starts above \(B\) and reaches
21.12 pmol/L at minute 300. For this calibrated \(B\), **every** choice of the
remaining coefficients misses that measurement by at least 4.46 pmol/L. This
gives the search a reason to revise the equation before spending more fits on
the same family. In eight of eleven meal training events, measured insulin fell
more than 1 pmol/L below the equation's lower bound. An untreated training event,
`train_011`, also fell from 25.59
to 22.57 at minute 41 before returning to 25.71. A term activated only by meal
input with zero initial activity would miss this second case. A next comparison
can preserve a stable fasting equilibrium and allow a transient increase in
clearance or suppression of production as the model's internal state changes.
The two trajectories do not identify which mechanism causes the decline.
Peak timing and late decline should be scored separately.

## Reproduce

From the repository root, run the following commands. The training and validation
drivers verify their saved plans and reuse completed stages on restart.

```bash
.venv/bin/python -m scripts.validate_t2_basal_equilibrium design
.venv/bin/python -m scripts.run_t2_basal_equilibrium run
.venv/bin/python -m scripts.validate_t2_basal_equilibrium run
.venv/bin/python -m scripts.audit_t2_basal_effect
.venv/bin/python -m scripts.report_t2_basal_equilibrium
```

The default output directory is `output/t2-basal-equilibrium-20261130`. Open
`REPORT.html` for plots, per-event measurements, both fitted models and the
fixed-coefficient comparison. The selection and fitting specification is in
[the experiment config](../configs/t2_basal_equilibrium_v1.json).
