# Which equations can improve one response while protecting the others?

[Interactive comparison](../output/orion-sensitivity-20261218/REPORT.html) · [Paired refits](../output/orion-sensitivity-20261218/final/summary.json) · [Extra protections](../output/orion-sensitivity-20261218/windows/summary.json) · [All five tasks](../output/orion-sensitivity-20261218/final-levels/summary.json) · [Parent breadth](PHASE_C_PARENT_BREADTH.md)

## Decision for construction

Keep the locked models. In T2 easy the algorithm identified a way to improve the shared insulin levels slightly by changing the insulin equation together with a slow glucose memory. The latter helped preserve other outputs. Improving the whole-curve score cost accuracy late in the response. Protecting those late errors as well removed almost all the gain. This is a training diagnostic. It gives a region of the graph to investigate and controls that a proposed edit must pass. It does not prove a particular physiological explanation, an incorrect equation, or a need for an additional state.

## Two linked graphs

The [equation graph](../src/autoformalism/research/equation_scopes.py) records equation ownership, declared and active edges, paths to observations and feedback cycles. It traces a shortest witness path even if a longer path also exists. Shared coefficients form one block carrying all their owners. Parameters fixed by the fitter and parameters used by initializers stay frozen. Fitted effective reachability can disappear at a zero gain, so every eligible block is screened, even one that currently lacks a path to the target.

The [second graph](../src/autoformalism/research/equation_sensitivity.py) links those blocks to measurements. Each measurement selects an event, an output and an operator, such as the whole trajectory after time zero, the final fifth of elapsed time, or a matched exposed-minus-control waveform. The metric, time window and averaging rule are part of its identity. For the same samples and a fixed positive scale, RMSE equals the scale times the square root of NMSE. Those scores have identical ordering. Different events, weights, phases or differences create distinct objectives.

Let $r_m$ be the signed prediction error for measurement $m$ in training standard-deviation units, and $J_{mB}$ its complete rollout Jacobian for block $B$. Trajectories evolve freely. Each column includes the effects of downstream dynamics and feedback. The edge records sensitivity magnitude $\|J_{mB}\|_F/\sqrt{n_m}$ and the signed coefficient gradient $2J_{mB}^T r_m/n_m$. The first can be large when the second vanishes. A shared shift can disappear on subtracting two trajectories. A strong connection need not offer a feasible correction.

## Conditional gain

For a block set $S$ solve a small constrained problem on the linearized residuals. With $\ell_m(d)=\|r_m+J_{mS}d\|^2/n_m$, minimize the average of $\ell_m$ over the target rows. Require $\ell_m(d)\leq\ell_m(0)+10^{-8}$ on every row, including each individual target event. Include the signed parameter bounds and linearized optimizer margins. Protecting squared residuals retains curvature even at zero error. A constraint on the loss gradient alone would be vacuous there.

One rollout derivative suffices for every combination. The method stores small Gram matrices of the residual and derivative columns. The scaled increment for coefficient $j$ uses units $\max(0.1,|p_j|)$ and has absolute limit $0.25/\max(1,s_j/0.01)$, where $s_j$ is the RMS derivative across equally weighted metric rows. This limits local extrapolation. Predictions at the edge of the box can still be inaccurate. Two deterministic directions probe the signed rollout on both sides with radii from $10^{-5}$ through $10^{-8}$ in the paired study. Bound-adjacent coordinates get individual inward probes. The two smallest radii must agree within $10^{-4}(1+|Jd|)$. The larger steps exposed local changes in slope. This check does not certify every coordinate or a whole nonlinear step.

Start with the [previous feedback block](PHASE_C_COUPLED_REFITS.md), or no free block for the general screen. Test each single extension and each pair. A pair has to improve on the base and both single additions. The difference must exceed the larger of $2\times10^{-8}$ and 0.01% of starting target NMSE. Prefer the smaller or earlier deterministic candidate within that margin. A failed solve leaves its comparison unresolved. The threshold is an exploratory effort-allocation rule, with no statistical calibration. The work grows quadratically in the number of equation blocks. A three-way interaction can escape this screen.

For each paired nomination, run [two nearby nonlinear starts](../scripts/sensitivity_refit.py) on the joint block and all its subsets, using the same call ceiling. Independently replay both terminals on the full graph. Require the original signs, mechanism and input removal checks, between-sample domain checks, phases, extrema, window, and individually protected trajectory errors. The inherited individual tolerance is $2\times10^{-8}$ in normalized squared loss. Agreement requires the original successful-terminal and 5% plus $10^{-8}$ loss checks. Compare the worse joint score against the better score of each comparator. An unfinished subset prevents a claim that both additions are needed.

## Training results

For each paired comparison the algorithm targeted the largest equal-event post-initial NMSE over unexposed events. This selected insulin automatically. The two overlapping training subsets contain the same exposed event and matched control. Full training uses 15 unexposed events and fold 1 uses 11. They do not provide independent intervention replications.

The final comparison allowed 220 forward evaluations per start after one 100-call control exhausted its budget. The base contains glucose and disposal. The winning addition is the insulin differential equation and the latent state `pz0`. Its fitted equation is $\dot z=g(EGP-EGP_0)-\exp(r)z$. The state enters glucose, which drives both insulin and disposal. The glucose effect on insulin can propagate through the insulin memory into disposal. The time constant of this glucose memory moved from about 215 to 213 minutes on the expanded full model.

| Fit | Local predicted reduction in insulin NMSE | Replayed reduction | Conclusion |
|---|---:|---:|---|
| Original, full | 0.0095% at best | No nomination | Below screening threshold |
| Expanded, full | 0.0909% | 0.1020% | Beats base. One insulin-only start exhausted 220 calls |
| Original, fold 1 | 0.0819% | 0.0874% | Beats base. One insulin-only terminal differed from its retained point |
| Expanded, fold 1 | 0.1113% | 0.1443% | Beats every tested subset. Adding insulin alone gave 0.0788% |

The full expanded model had the following results. The table uses start zero after agreement. The final column repeats the joint fit with additional guards on each output's paired absolute levels after onset, its final-fifth unexposed RMSE and the selected contrast window. These constraints use a replay tolerance of $10^{-11}$ on squared normalized errors. They were added after inspecting the earlier training results.

| Training measurement | Before | Joint | Extra protections |
|---|---:|---:|---:|
| Insulin NMSE | 0.020705875 | 0.020684761 | 0.020705857 |
| Glucose NMSE | 0.007122602 | 0.007119048 | 0.007122609 |
| Disposal NMSE | 0.008636039 | 0.008614142 | 0.008636039 |
| Insulin difference RMSE, pmol/L | 0.44239 | 0.44060 | 0.44239 |
| Insulin pair level RMSE, pmol/L | 12.76015 | 12.81533 | 12.76014 |
| Insulin final-fifth RMSE, pmol/L | 5.22986 | 5.30760 | 5.22986 |
| Glucose window RMSE, mg/kg | 0.145365 | 0.145450 | 0.145365 |

The average timing error on the 11 matched insulin peaks stayed at 14.36 minutes after the joint fit. Two observed peaks remained unmatched. The small change in glucose window RMSE was within the inherited squared-error tolerance. It illustrates why passing a tolerance cannot guarantee an unchanged metric.

Restoring only the insulin coefficients to their starting values raised insulin NMSE to 0.02073518. Restoring only the memory parameters left insulin slightly better than the joint fit at 0.02068341, but glucose and disposal worsened to 0.00712670 and 0.00862862. This second rollback broke 23 individual or paired limits on both starts. These are fixed-endpoint substitutions. A new optimum after removing the block may behave differently. The two reoptimized subsets are the stronger controls.

With the additional metrics all three joint refits reached agreement, and all three reductions fell below 0.00021% relative. Repeating the local screen with those additional margins yielded no qualifying alternative. One pair of memory blocks on fold 1 expanded remained numerically unresolved. This justifies keeping the incumbent and testing a new functional direction. It supplies no proof that the family cannot improve.

## Scope across tasks

The independent level-only screen considers all five full-training choices. It starts with an empty block. For scalar models it targets the worst event and protects the others. For multiple outputs it targets the worst output averaged across all events. The basin and both CSTR fits had no qualifying local improvement. Basin required 20 finite-difference calls to replace nonfinite symbolic derivatives after two-step and grid checks. T2 hard had no eligible fit. On T2 easy the proposed one-step insulin and disposal adjustment reduced mean insulin NMSE but violated three event-output limits on replay. It was never adopted. This separate screen uses a different objective and lacks the paired restrictions. It cannot isolate the effect of any one guard.

A synthetic hidden-buffer test recovered the gain correction while protecting the observed responses. A second test requires a compensating block with zero direct sensitivity to the target. These controls test the procedure independently of the T2 names. Only the T2 locks had enough context for a paired nonlinear refit in this rehearsal.

## Reproduction

All decisions use only the current training subset. Each launcher verifies the input receipts and resumes from sealed checkpoints. Use a new location if the source, budget or inputs change. The generated local reports are excluded from Git. There are no LLM calls, validation or test forecasts, or changes to prior model choices.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
locks=output/protected-rehearsal-20261217/rehearsal
feedback=output/orion-automatic-feedback-20261217/results
expanded=output/compensation-rehearsal-20261217
root=output/orion-sensitivity-20261218
.venv/bin/python -m scripts.screen_locked_equations --source "$locks" --out "$root/final-levels"
.venv/bin/python -m scripts.run_equation_sensitivity --source "$locks" --feedback "$feedback" \
  --expanded "$expanded" --out "$root/final" --workers 6 --budget 220
.venv/bin/python -m scripts.confirm_selective_metrics --source "$root/final" --locks "$locks" \
  --feedback "$feedback" --expanded "$expanded" --out "$root/windows" --workers 4
```
