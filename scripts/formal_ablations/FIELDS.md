# Frozen method and controls

Open REPORT.html locally in a modern browser. It contains all numerical curves,
equations, feature tests and comparisons. Use the two model selectors in
the trajectory section to compare any two policies. The data cover training
and validation only. The experiment provides no test scores.

The repository includes an independent check of this download. With Python
3.11 or newer, run the following from the project root. It only needs the
standard library, the published archive and the checked-in receipt file.

```sh
python scripts/formal_ablations/verify_export.py /path/to/COMPARISONS.zip
```

The verifier checks each file against the manifest and uses the columns in
`trajectories.csv` to reconstruct the training variances, mean and worst
NMSE per presentation, and three aggregate weightings. The graph and feature
checks require the original evaluator and are reported separately.

## Reading the tables

- `summary.csv` shows means by presentation, distinct numerical training panel
  and event. `presentations.csv` contains all individual scores and equation
  identifiers. Each policy covers every presentation. The validation rows
  repeat the work and complexity of the corresponding training fit.
- `paired.csv` and `by_presentation.csv` report the **alternative minus the
  reference**. Negative values favor the alternative. A material difference
  exceeds max(0.0001, 0.05 × smaller NMSE). The strict counts ignore that
  tolerance. The sensitivity range successively excludes one entire panel
  from the equal-panel average, with all models held fixed. It describes
  dependence on a panel. It is not a confidence interval.
- `by_panel.csv` shows how each panel contributes to the two full-roster
  differences. Each contribution column sums to its corresponding mean change.
- `turning_points.csv` identifies measured double peaks. The ordering check
  requires a predicted double peak and a dip at the measured turning times.
  A delayed peak can fail this check even if two peaks are present.
- `all` includes every presentation. `opportunity` includes cases eligible
  for the indicated operation. `requested` in the operation-source experiment
  restricts to the training trigger. No split selects on eventual success.
- `targets.csv` gives one event and target per row per policy.
  `trajectories.csv` includes the actual sample and one forecast column per
  policy. The first sample is shown and excluded from scoring. The RMSE is
  in target units. NMSE divides the post-start mean square error by the
  population variance of that target over the full training panel including
  starts. Average targets within event, events within presentation and finally
  presentations equally. Panels may have several presentations.
- `criteria.csv` lists individual measured checks. Complete features require
  all their component checks on the same event and target. Paired counts
  preserve gains and losses separately. `protection.json` reconstructs the
  first coefficient or provisional expansion choice where a previously
  satisfied individual feature blocked the best otherwise eligible checkpoint
  on the common training path. Later graph choices can also differ.
- `contrasts.csv` shows matched differences, on minus off. Peak time denotes
  the maximum absolute **measured difference**. A changing auxiliary history
  is a possible competing explanation. "Isolated" means no other supplied
  auxiliary history changed. A response check is not causal confirmation.
- `prefit.csv` compares earlier and later exclusion on the same finite
  constructor menus. Timings are CPU seconds. The work here is separate from
  post-construction revision. Blank fields mark other construction methods.
- `decisions.csv` provides one row for each logical expansion decision.
  Reply-conditioned validation results are a post-hoc diagnostic. Use
  `request_id` to identify reuse. The assignments and budgets were fixed
  before the comparisons. No model was selected on the basis of these rows.
- `operations.csv` records three aligned slots for each of the three sources
  at each expansion opportunity. Generation costs are counted once per
  physical request in `analysis.json`. The two 20B swaps each affect only
  one round. Missing answers leave slots unused in the proposer-only arm.
  Bank entries use the original recorded trials. Per-policy total work
  appears in the score tables.
- `calls` counts solver objective evaluations during revision. Construction,
  ranking, audits, numerical replay and generation are separate. The extra
  pass's total includes the primary run. `incremental_calls` for this control
  gives the marginal expense. States, edges, terms and operations count
  **additions** relative to the constructed parent in the recorded complexity
  rule. Only graph routes contribute to its edge count.

## Reading the equations

Use `equations_id` in `presentations.csv` to look up a record in
`equations.json`. The displayed variables q and u are solver coordinates.
They can be centered and scaled. The clock s may use a different time scale.
The initial states and supplied values are in training order followed by
validation order. `analysis.json` links each policy to the mathematical
identity, numerical replay and the original ordered event identifiers.
The exact model archives remain the authoritative input to the solver.
The maximum replay gap measures agreement between numerical integrations
in units of the target's training standard deviation.

The report is descriptive. Public pathway representation, trajectory
accuracy and support for a scientific hypothesis are distinct. The public
specifications lack a calibrated observation-error model. The scientific
assessment remains unresolved. No condition was selected for deployment
from these comparisons.
