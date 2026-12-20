# Reproduce the automatic construction diagnostics

20 December 2026 · Training events only

The [primary study](PHASE_C_SHARED_GRAPH_RESULTS.md) and its forecasts
are fixed. All of these programs work downstream of those records.
Reference trajectories in this analysis come solely from the public
training data. No figure label, omitted answer or numerical diagnostic
is supplied to a fitting command.

## What the plots compare

* **Two peaks.** The plot includes every canonical two-output event
  with two prominent peaks in the second output under the primary 2%
  prominence rule. Left and middle panels are complete omitted events.
  The right panels use all events for fitting. They show the difference
  made by seeing the intervention.
* **Contributions.** For the compact ODE, inspect each component of
  the second equation along its predicted trajectory. Then turn off
  individual terms and simulate the whole graph again. Holding the
  remaining coefficients fixed measures dependence on the fitted term.
  Re-estimating the other coefficients would ask a different question.
* **Omitted schedules.** Compare the two ways of leaving out events on
  exactly the same input, including the optional [extra training fits](PHASE_C_GRAPH_COMMAND_SELECTION.md)
  where applicable. The scores use the corresponding fitting variances.
  Use [fixed prediction bounds](PHASE_C_GRAPH_SELECTION_LIMIT.md) to
  examine what could change through selection alone.
* **Timing.** Both sets of predictions undergo the same [clock
  analysis](PHASE_C_GRAPH_RETIMING.md). All outputs on one trajectory
  share the same warping function. The pass count for the actual ODEs
  always uses their own unaltered predictions.

## Commands

Run the primary study, the [term removals](PHASE_C_GRAPH_ATTRIBUTION.md),
[rate changes](PHASE_C_GRAPH_SPEED.md), [event comparison](PHASE_C_ORION_NESTED.md),
[command split and interval audit](PHASE_C_COMMAND_EXTRAPOLATION.md) and
[grouped comparison](PHASE_C_ORION_GROUPED.md) first. Use the original
result paths below or substitute their equivalents. Pass the eight
public training directories to the timing programs as positional arguments,
as for the command split. Use the environment and numerical libraries of
the primary run. The subdirectories are separate so interrupted calculations
can be resumed without replacing previous records.

```bash
set -eu
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
b=output/automatic-construction-20261220
u=artifacts/phase-c-development-final-v2/public
earlier=output/orion-nested-20261220/panel
grouped=output/orion-grouped-20261220/panel
timing=output/graph-retiming-20261220
guide=docs/PHASE_C_GRAPH_FIGURES.json

python -m scripts.graph_retiming.study --root "$b" --comparison "$earlier" \
    --out "$timing/event-complete" --assignment event --workers 2 "$@"
python -m scripts.graph_retiming.study --root "$b" --comparison "$grouped" \
    --out "$timing/command-complete" --assignment command --workers 2 "$@"
python -m scripts.graph_supplement --root "$b" --earlier "$earlier" \
    --grouped "$grouped" --public "$u" --labels "$guide" \
    --out output/automatic-followup-20261220 --timing-study "$timing"
python -m scripts.graph_supplement.peaks --root "$b" --public "$u" \
    --labels "$guide" --out output/graph-illustrations-20261220 \
    --names 'Plasma glucose' Insulin --time-unit minutes \
    --caption 'T2 hard   /   Does the model recover both insulin peaks?'
```

Open `REPORT.html` directly. The display labels and example are optional for
the dashboard. The peak figure requires a selected packet with two outputs
and events with two peaks. It is a visualization of that packet. Its title,
units, and example selection never enter either construction or scoring.

The CSV file gives one row per omitted event per assignment. The column
`including_segments` admits steady stretches of input. The `final`
column additionally uses the optional inner comparison when applicable.
Use the former to evaluate the interval change and the difference between
the two for the selection change. The latter performed worse in the grouped
study. The localized scales mean that the numerator and denominator can
both change between assignments.
