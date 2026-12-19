# Explaining a revision with a dependency graph

[Interactive explorer](../output/orion-paths-20261218/REPORT.html) · [Current pipeline](PHASE_C_PROTECTED_REHEARSAL.md) · [Controlled comparison](PHASE_C_MATCHED_REVISIONS.md) · [Trace index](../output/orion-paths-20261218/index.json)

The graph describes how the existing pipeline reached a decision and how the fitted model connects that decision to observed outputs. Construction, repair, fitting and selection finish before this analysis starts. The analysis cannot nominate a term, choose a parent, admit a revision or change a locked forecast.

## Reading the evidence

1. **Decision history.** Read the original parent’s recorded action and reasons, attempted repairs, and the branch behind the selected export. Keep any later experimental revision separate. An abstention has a reason and no fitted graph.
2. **Equation dependencies.** In the fitted equations draw an arrow from each active source to its receiving equation. An upstream quantity can reach the equation along these arrows. A downstream quantity can be reached from the equation. A feedback loop can put a quantity in both groups. A path shows a possible influence. It does not establish its magnitude, direction or scientific validity.
3. **Measurements.** For each output link the equations that can reach it to the measured rows indexed by event and metric. The same predicted trajectory can have smaller overall error and a larger late error. Keep the measurement window and operator on the observation side. For a fixed event, window and scale, RMSE and NMSE give the same ordering. A missing timing measurement stays unknown.

In symbols, a parameter block \(B\) occurs in equations \(Q(B)\). A possible link to measurement \((e,y,m)\) exists when at least one equation in \(Q(B)\) can reach output \(y\), including a zero-length path. The measured change is \(m_e(\hat y_{\mathrm{revised}}, y)-m_e(\hat y_{\mathrm{control}},y)\). This is a difference between **complete fits**. Even when the edit introduces one coefficient, the difference also includes jointly refitted parameters. The graph never assigns the entire measured change to each possible path.

## Formulating the existing algorithm

We can describe construction, fitting and revision with one graph even when the implementation uses several independent routines. Let \(q_i\) be the right-hand side of a differential equation or the definition of an algebraic variable. Write an edge \(x_j\to q_i\) when the fitted expression depends on \(x_j\), and an edge \(q_i\to x_i\) for the variable it defines. Collapsing each equation and its output gives the signal graph shown in the explorer. A shared coefficient has edges to **all** equations that use it. Feedback is allowed.

For measured output \(y\), let \(\hat y_e(\theta)\) be the complete rollout on a training schedule \(e\). Write \(O_r\) for an operation on one or more trajectories and \(L_r\) for the discrepancy after that operation. The evidence attached to measurement row \(r\) is

\[
  d_r(\theta)=L_r\!\left(O_r(\hat Y(\theta)),O_r(Y)\right).
\]

Examples of \(O_r\) include taking the full insulin trajectory, taking only its final fifth, subtracting a matched control, and locating a peak. A contrast row touches **both** schedules. If two forecast errors are equal they cancel in the difference, even when both absolute errors are large. For squared loss on a fixed vector of scaled samples, the local sensitivity is \(2J_r^\top r_r/n\), where \(r_r\) is the prediction residual and \(J_r\) its parameter Jacobian. A path permits a nonzero sensitivity but need not produce one. The explorer reports reachability and measured errors. It does not compute a gradient of discrete peak time or assign signs to edges from observational differences.

| Existing operation | Graph interpretation | Evidence needed |
|---|---|---|
| Static path repair | A required input cannot reach the requested output | Public requirement and declared dependencies |
| Numerical recovery | The route exists, but an apparently weak effect may reflect the fitted coefficients | Independent starts, replay and support on the relevant schedules |
| Response revision | Direct and delayed paths compete to explain a time course | A measured input contrast and protected absolute levels |
| Admission or abstention | Changes can propagate to several measurement rows | The existing domain, mechanism, timing, error and numerical checks |

This formulation separates the set of rows an edit **could** touch from the subset the runtime actually checks. It also distinguishes a change of graph from movement within the same equations. It leaves every trigger, candidate family, optimization constraint and ranking decision in its original implementation.

Across the 25 original decisions, the coupled basins retained the first parent five times. CSTR-easy chose the same type of required-path repair five times. CSTR-hard retained the second parent in all five subsets, despite attempts to add memory. T2-easy admitted a response repair twice and abstained three times. Both admitted fitted graphs had direct and delayed routes from the same administered input to insulin, with different parent identities and internal state names. The two fits share the same intervention, so repeated selection is weaker evidence than replication on different interventions. All five T2-hard decisions abstained.

## An existing repair in CSTR-easy

In [fold 1](../output/orion-paths-20261218/cstr-easy/fold-1/paths.json), the original pipeline recorded that jacket-feed temperature (`Tjf`) had no route to the output in parent `p00`. Its path repair selected `p00-r00`. All four training complements and the full fit have the active path

```text
jacket-feed temperature (Tjf) → proxyState → pz → reactor temperature (T)
                                   ↑                       │
                                   └───────────────────────┘
```

This is an example of the existing repair procedure. No optional edit was attempted on this task. The graph explains where the missing route was restored. The route alone cannot establish that the two internal states represent the true reactor physics.

## A measured tradeoff in T2-easy

In [fold 1](../output/orion-paths-20261218/t2-easy/fold-1/paths.json), the original protected response fit retained direct and filtered administered-insulin inputs. The optional comparison subsequently changed the insulin equation by adding an interaction between glucose and recent ingestion. Selected paths in the edited export are

```text
meal rate → meal memory (autoM0) → insulin (I) → delayed action (autoM1) → disposal (U)
                                       ↑   ↑                  │
                                       │   └──────────────────┘
glucose (Gp) ──────────────────────────┘
glucose (Gp) ──────────────────────────────────────────────────────────────→ disposal (U)
```

The insulin equation can affect disposal through delayed action. It has **no path back to glucose** in this fitted graph. The glucose change is consistent with joint refitting of the glucose equation and its internal states. The disposal equation retained its form, but several of its coefficients also changed.

On the 12 fitting events the protected disposal NMSE fell slightly. The omitted training event `train_007` illustrates why each measurement needs its own entry.

| Output and metric | Unchanged-equation control | With experimental edit |
|---|---:|---:|
| Insulin NMSE | 0.01879514 | 0.01864093 |
| Insulin RMSE over final fifth | 0.97625 | 1.05684 |
| Disposal NMSE | 0.00592846 | 0.00596710 |
| Disposal RMSE over final fifth | 0.09188 | 0.08826 |
| Disposal absolute terminal error | 0.21149 | 0.20479 |

The whole-event insulin and disposal changes have opposite signs. Restricting attention to the final fifth reverses **both** comparisons. This example was inspected after scoring. It supplies no new training rule or independent estimate of generalization.

## Reproduce the trace

The reader checks the original rehearsal, matched decisions and archived training scores. It writes one sealed explanation per decision and a final index for all 25. Repeating the command verifies the same records. No benchmark tables, validation or test outcomes, model search, numerical rollouts or LLM calls are needed.

```bash
PYTHONPATH=src:. .venv/bin/python -m scripts.describe_revision_paths \
  --source output/protected-rehearsal-20261217/rehearsal \
  --matched output/orion-matched-20261218 \
  --out output/orion-paths-20261218
PYTHONPATH=src:. .venv/bin/python -m scripts.show_revision_paths --root output/orion-paths-20261218
```

`current_history` and `current_graph` describe the existing policy. `optional_study` records the experimental nomination, fitting guard evidence and decision. Its numerical margins are available only where the earlier study archived them. `revision_vs_control.outputs` links outputs to edited equations and changed pre-existing coefficients. `omitted_training.events` supplies measurements keyed by the same output. Full fits have no omitted measurements. The code records one shortest witness per reachable pair, shared coefficient owners and separate declared and active routes. It omits parameter-level attribution through initialization and rejects changes to existing initializers.
