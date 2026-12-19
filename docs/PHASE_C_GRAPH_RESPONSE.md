# What can the training interventions really distinguish?

19 December 2026 · [Research release](PHASE_C_GRAPH_RELEASE.md) · [Intervention audit](../scripts/graph_release/response_audit.py) · [Initial value audit](../scripts/graph_release/start_audit.py)

The following are retrospective explanations of **unchanged estimates**. The training audit uses the 17 full-training models from the existing development suite. The extrapolation calculation uses predictions and input designs alone from the independent transfer study. It neither opens the evaluator's withheld trajectories nor rescores any revision.

## 1. One intervention can settle a necessary dependence

Consider a deterministic model with a unique solution, common equations and parameters, and initial conditions that coincide when the measured starts and preparation agree. If its graph omits every route from one changed input to an output, the output must coincide across two events identical in all other relevant respects. This applies to the entire upstream dynamics. Equality of the two observed initial values of a single output is insufficient when another hidden or explicit driver differs. If the measured difference is $g$, an equal prediction has worst absolute error at least $|g|/2$. This bound is tight at the midpoint of the measurements.

**Example in CSTR-hard.** The reactor had the same measured start and common hidden preparation in `train_001` and `train_002`. Only feed concentration changed. At time 9.7 their observed temperature difference was 22.803762 K. With these assumptions and exact data, a model omitting the feed concentration history must incur at least 11.401881 K absolute error on one of the readings. A bound smaller than this is already enough to challenge that omission. The full-training model gave 22.990167 K.

The pair establishes a need for some path. No other time point is needed for this particular logical conclusion. Additional observations distinguish candidate gains, intermediate states, lag times and response shapes. A sharp witness selected by inspecting a noisy curve would need simultaneous error control. The [statistical procedure](PHASE_C_GRAPH_CONDITIONAL.md) builds the partitions from the design, conditions on the fitted bank and updates once. Do not add the same pair again as independent Bayesian evidence.

**Counterexample in CSTR-easy.** The same two records now supply concentration $C$ and jacket temperature $T_j$ as auxiliary histories. They differ as well. Equality without a direct feed term need no longer hold. A disjunction follows from data unless the public contract supplies extra information.

## 2. Disentangle the model response from a match of the totals

For each input-output combination independently, examine every pair of complete training records with equal grid, covariates and measured starts and exactly one differing primary forcing. Among post-start times choose the largest absolute observed gap. The run with the higher measured output at that time is coded 1 and the other run 0. Separately switch the primary forcing $u$ and the block of other supplied auxiliary histories $a$ in full replays. Write $F_{ij}$ for the forecast using $u_i,a_j$. At every time define
\[
 C_u=\tfrac12[(F_{10}-F_{00})+(F_{11}-F_{01})],\qquad
 C_a=\tfrac12[(F_{01}-F_{00})+(F_{11}-F_{10})].
\]
These are the two orders of switching averaged equally. Terms depending on both groups are shared between them. Always $C_u+C_a=F_{11}-F_{00}$. The input contribution includes all internal dynamic routes available to that input. It does not identify a particular direct coefficient. Combinations of histories from different runs may be physically impossible. These are model diagnostics.

Of 17 full-training exports, the automatic rule found 33 examples across the suite, including related variants. Where no eligible pair exists, it reports no example. The units are those of the indicated output. Figures below are rounded.

| Task | Changed input, output | Pair, high minus low | Time | Measured | Fitted | Input $C_u$ | Auxiliaries $C_a$ |
|---|---|---|---:|---:|---:|---:|---:|
| CSTR-hard | Feed concentration, T | 001 − 002 | 9.7 | 22.804 | 22.990 | 22.990 | 0 |
| CSTR-easy | Feed concentration, T | 001 − 002 | 9.7 | 22.804 | 22.804 | 11.429 | 11.375 |
| CSTR-easy | Jacket feed temperature, T | 009 − 010 | 9.5 | 25.776 | 25.776 | ≈0 | 25.776 |
| T2-easy | Administered insulin, I | 015 − 003 | 44 | 15.992 | 15.840 | 16.019 | −0.180 |
| T2-easy | Meal, plasma glucose | 005 − 000 | 60 | 216.274 | 219.568 | 0 | 219.568 |
| T2-easy | Meal, I | 005 − 000 | 95 | 557.516 | 504.894 | 61.738 | 443.156 |

### What the T2 equation did

Let $u$ be the administered insulin rate. The revised fitted equation contains the following component in addition to the rest of the model $f$.
\[
   \dot I=f(G_p,I,m_0,m_1)+12.70461u-13.20937z,\qquad
   \dot z=e^{-1.07388}(u-z),\quad z(0)=0 .
\]
The earlier term $f$ relaxes insulin toward a nonnegative function of plasma glucose, meal memory and insulin memory. The new terms supply a fast positive response and opposing delayed response. A prolonged constant infusion eventually gives a *negative* net contribution from this pair alone, so no long-duration physiological interpretation follows. The total includes feedback through other terms. At minute 44 on the observed design, changing the infusion first or last gave 16.01937 and 16.01930 pmol/L, respectively. The remaining difference comes from the supplied EGP and tissue glucose histories.

The fitted glucose derivative has a nonzero meal coefficient of 0.00949847. The contribution of switching the meal alone is zero to stored precision at the largest measured difference on this pair. Its largest absolute contribution at any measured time in that pair is only 0.101133. The measured profiles for E, EGP and tissue glucose move with the meal. The equation uses these histories in its forecast. A path exists and can transmit a detectable effect under a probe, yet most of the actual prediction may depend on other signals. Requiring numerical evidence for a path and requiring a substantial response on a particular population are different scientific specifications.

The meal-to-insulin comparison also shows the cost of an interaction. Switching meal first changes the prediction by 27.669. Switching it last changes the prediction by 95.807. The reported 61.738 is the mean. Both orders are kept in the receipts. None of these contrasts is a fresh validation. Only 4 of 16 omitted training events received a forecast in the independent-complement exercise for this T2 variant. The full-training decision still has a warning.

### Reproduce a training example

~~~bash
export PYTHONPATH=src:.
n=phase_c_dalla_man_t2_canonical_named_easy_rates_v1
p=output/graph-freeze-20261219
python -m scripts.graph_release.response_audit \
  --public "artifacts/phase-c-development-final-v2/public/$n" \
  --export "$p/final-panel/$n/full/export.json" \
  --root "$p/response-audit/$n"
~~~

## 3. A lower bound on forecasting a new initial condition

The [independent evaluation](PHASE_C_ORION_FINAL_TRANSFER.md) recorded a large fourth-event error on `silver`. A change of initial conditions occurred alongside the new input. We can ask a question that does not require the withheld observations. How much can two different initializations of the same fitted ODE disagree on this new design while producing identical predictions on *every* fitting record?

Let $w$ stack 1 and the scaled measured initial values, and let $W$ stack the training rows $w_i^\top$. Alter the hidden initial state by $Cw$, where $CW^\top=0$. This shared affine map is invisible on the entire training set. A point lies outside the measured affine span if $P w\ne0$, where $P$ projects onto $\ker W$. We test exact membership on stored rational values with a basis of integer null vectors. This is a necessary warning of extrapolation for that family. An in-span point can still be outside the convex hull or outside the support of an unknown nonlinear law.

For affine dynamics in normalized coordinates, form $S$ by stacking the linear maps from a hidden initial displacement to each measured forecast. These are obtained from the matrix exponential. For each time and target divide the response in physical units by the target's training standard deviation and the square root of the number of times times the number of targets. Squared Euclidean separation thus uses the evaluator's NMSE units. Assume positive variances.

**Proposition.** For perturbations with $\|C\|_F\le1$ in the declared coordinates,
\[
  \sup_{CW^\top=0,\ \|C\|_F\le1}\|SCw\|^2
   = \|S\|_{\rm op}^2\,\|P w\|^2 .
\]
*Proof.* $C=CP$. The result is bounded above by submultiplicativity and $\|C\|_{\rm op}\le\|C\|_F$. If $P w=0$ it vanishes. Otherwise take $C=v(P w)^\top/\|P w\|$ with $v$ a leading right singular vector of $S$. The bound is attained. $\square$

For any two such permissible worlds $f_0,f_1$ with identical training observations and the same test design, every estimator has worst-world expected squared error at least $\|f_1-f_0\|^2/4$. Average its risks in the two worlds. This equals its risk about the midpoint plus the stated constant. Taking the larger risk cannot decrease that average. This is a bound for a *class allowing both initializations*. It is neither a lower bound on the loss actually incurred on this event nor a claim about the evaluator's hidden system.

**Measured example.** In `silver` all 12 training events started at angle zero. The fourth forecast started at 0.11. Write $a$ for angle in units of 0.895049734, $p$ for push in units of 1.58 and $s$ for time in units of 10. The selected equations, rounded here, were
\[
 z_1'=125.967169(p-z_1),\quad z_2'=125.967127(a-z_2),\quad
 a'=119.367126a+1.359329z_1-121.431157z_2 .
\]
Both hidden starts are zero. Replacing the second one with $z_2(0)=a(0)$ changes no fitted trajectory. On the new start it changes the initial physical slope by −1.33574 and the angle by up to 0.611874 at time 0.75. The normalized separation is 1.069251, so the two-world lower bound is **0.267313**. The actual event score was 1.033210. We cannot infer which initialization the evaluator used from this calculation.

All twelve fourth designs were outside the start span. Only three issued models had affine dynamics and hidden states eligible for this particular calculation. The unit squared radii were 1.069385 for `silver`, 0.004436 for `topaz` and 0.000622 for `radial`. A varying start is therefore a warning whose importance depends on the fitted dynamics. The report interface warns about extrapolation without changing the prediction. The numerical radii use the frozen continuous law and assumed relative scale. The initialization alternatives in this audit are an extension for sensitivity analysis.

~~~bash
python -m scripts.graph_release.start_audit \
  --source output/graph-freeze-20261219/blind-4 \
  --challenge output/orion-freeze-20261219/blind-4 \
  --root output/graph-freeze-20261219/start-audit
~~~
