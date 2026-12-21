# When to ask for a new equation family

[Earlier family comparison](PHASE_C_FAMILY_EXPANSION.md) · [Training rehearsal](PHASE_C_FULL_TRAINING_REHEARSAL.md) · [Decision rule](../scripts/shape_screen/choice.py) · [Paired response audit](../scripts/shape_screen/response.py)

The algorithm can choose **where to revise** and **when to ask**. The language
model can propose several mathematical shapes for that location. The algorithm
then assigns their arguments, fits the resulting candidates and checks the
whole system. The current evidence favors early exploration and keeping the
original equation available throughout. A decision to keep a model means
that this particular screen found little repeatable benefit from a change.
It says nothing about the validity of its mechanisms.

All results below use training data. The extra shapes in these measurements
were fixed in advance. A [separate trial](PHASE_C_FAMILY_PROPOSAL_TRIAL.md)
now evaluates GPT-OSS-20B proposals on the same training problems.
The experiments leave the registered models and the 15 original requests
unchanged. No recommendation depends on validation or test outcomes.

## Why the earlier comparison covered 11 of 28

The [original derivative calculation](../scripts/curve_families/tangent.py)
changed one measured differential equation at a time. It required a measured
start, a self-dependence, adjustable gains, and no path from that output
back into another equation. Under these conditions the other trajectories
can be held fixed while differentiating. A fitted model can be perfectly
usable for prediction while violating those assumptions.

| Variants | Count | First applicable condition |
|---|---:|---|
| T1, easy device, named CSTR-hard | 8 + 2 + 1 | Supported by the scalar comparison |
| T2 | 8 | Several measured outputs can change together |
| Detention basins | 4 | Fixed context and physical flow constraints require a different treatment |
| Hard device and obfuscated CSTR | 2 + 2 | Different stored equation representations |
| Named CSTR-easy | 1 | The observed temperature is algebraic. Its stored differential equation evolves a hidden state |

All 28 fitted parents reproduced the saved forecasts for their 408 training
events. The new diagnostic propagates equation changes through the coupled
system. A full matched refitting comparison is still available only for the
original 11.

## How the algorithm chooses

1. Freeze the public training packet, parent, forcings and initial states.
   [Numerical adapters](../scripts/shape_screen/kernels.py) dispatch on the
   equation representation. No decisions use a benchmark identifier, a
   hand-picked event or a specific output name. For the typed representation
   the [compiler](../scripts/shape_screen/typed.py) uses the existing restricted
   expression grammar and algebraic evaluation order. The adapters rely on
   the contracts inherited from the earlier pipeline.
2. Enumerate applicable locations. They can include measured and hidden
   derivatives, algebraic outputs, a change in the speed of a process, or a
   shared coefficient applied at every incidence. A change in a shared
   transport coefficient affects both sides. Original initial values stay
   fixed. Only currently active arguments of an equation are considered.
   Adding a missing edge is a separate graph operation.
3. For each varying argument use \(X=\tanh((x-m)/s)\), where \(m\) is the
   median initial level and \(s\) the largest absolute departure on the
   parent's simulated or supplied training paths. Evaluate each change
   within each Runge–Kutta stage, propagating its effect to all outputs.
   No future target measurement is a forcing.
4. Compare leaving the model unchanged, locally refitting existing
   coefficients, adding simple terms, and probing more flexible dependence.
   Simple terms are \(X_i\) and \(X_iX_j\), including squares. The flexible
   probe adds centered hinges at \(-0.35,0,0.35\) and \(X_iX_j^2\).
   These are diagnostic directions. They do not prescribe the final form.
5. Fit each local correction while omitting one training event and apply
   it to that event. Repeat for every event. For each action take the site
   with the lowest mean correction error, retaining ties within numerical
   resolution. Prefer the more flexible action only if its mean gain over
   **each** cheaper action exceeds both the estimated numerical floor and one
   paired standard error, with at least two improved events in each comparison.
   This threshold is a heuristic for spending computation. The parent,
   scales and choice of site use all training events, so the score cannot
   estimate independent forecast accuracy or give a probability of correctness.
6. Recheck on a finer mesh. Defer if the action or location changes. For
   a requested expansion, ask for three placeholder expressions. Enumerate
   legal assignments and scales, compare full rollouts, and retain
   unsuccessful attempts and the unchanged model for reference.

For output \(k\) in event \(j\), divide each residual and sensitivity
after the start by \(\sigma_k\sqrt{p n_j}\), with \(p\) outputs,
\(n_j\) post-start samples and \(\sigma_k\) the training output standard
deviation. Call the resulting residual vector \(r_j\) and sensitivity
matrix \(V_j\). The local screen minimizes

\[
\sum_{j\ne i}\|r_j-V_j b\|^2
+10^{-3}\sum_l b_l^2\sum_{j\ne i}\|V_{jl}\|^2
\]

for the correction evaluated on event \(i\). Drop directions with zero
training energy. Singular formal derivatives can occur inside a finite
forecast, for instance when factoring a power at zero flow. The
[implementation](../scripts/shape_screen/flow.py) then checks both signs
of a perturbation and two step sizes on the complete forecast. It defers
if these checks disagree. The largest discrepancy from the saved parent
at the chosen resolutions was below \(8\times10^{-6}\) training SDs.

## Training experiments

### 1. Does earlier expansion improve fitted training error?

The [matched timing experiment](../scripts/shape_screen/delayed.py) held
the original fitter, protection rules, event data, starting graph and
maximum budget constant. Every branch used all three visits and two
starts per visit. Both endpoints reproduced the archived measurements.
The starter shapes were \(X\) and \(XY\). Expansion added
\(\sin X,\tanh X,\exp(-X^2)\), with the added term centered at zero.
All shapes may bind to existing arguments only.

| When extra shapes become available | Mean training NMSE | Better | Same | Worse |
|---|---:|---:|---:|---:|
| Never | 0.01591021 | 0 | 11 | 0 |
| Immediately | 0.01572642 | 5 | 6 | 0 |
| After one ordinary visit | 0.01590292 | 3 | 8 | 0 |
| After two ordinary visits | 0.01590947 | 1 | 9 | 1 |

Each count compares with the starter-only search. A visit can reject the
proposed edit. The 11 variants share six distinct sets of numeric training
trajectories. Giving each such set equal weight also favors immediate
expansion (0.01446867 versus 0.01464023). Two presentations of one easy
device supplied most of the overall gain. There the first successful
choice changed from a starter term to a centered Gaussian. Delaying access
to that shape lost the gain under the same budget.

The original single-output screen requested expansion in 6 of 11,
covering 2 of the 5 improvements. The full-graph screen requested it
in 7 of 11, covering 3 of 5. The two calculations use different adjustable
coordinates. These are retrospective comparisons with three fixed extra
options. Either rule would miss useful opportunities if used as a veto.

The missed opportunities matter even when the overall average looks
good. If we use the immediate result only where the full graph recommended
expansion and use the starter result elsewhere, mean training NMSE is
0.01573778. This retains 93.8% of the absolute reduction achieved by
expanding on all 11. Yet the rule missed the largest **percentage** gain
on any single variant, a 5.53% reduction on named CSTR-hard, and a 1.91%
reduction on named perturbed T1-easy. The rule retained only 28.3% of
the total if we sum the relative gains instead. To reproduce these
fractions from `SCORES.csv`, sum `starter_only - immediate` over rows
with `action=ask` and divide by the sum over all matched rows. For the
second fraction divide each difference by its own `starter_only` first.
This comparison changes access to the extra shapes and keeps all six
fitting starts. It measures no saving in the number of fits.

### 2. Which equation should receive a trial?

The shared diagnostic examined **105 locations** across 28 variants,
recommending 9 expansions, 9 trials of existing forms, and 10 unchanged
models. All decisions agreed across the two integration resolutions.
The 18 nominated models had 76 locations between them.

For example, on canonical named T2-easy the algorithm compared eight
locations. Both the starter and flexible corrections selected the insulin
rate. Their mean errors in the local approximation were 0.007797 and
0.007039 respectively, versus 0.012118 for no change and 0.014671 for
a coefficient update. The extra flexibility helped in eight of 16 events.
Its mean advantage over the starter correction was 0.000758, barely above
the 0.000753 paired standard error. These are estimates for ranking
computations. The realized gain after integrating a particular term can
be much smaller.

I also checked sensitivity to the decision threshold by repeating the
comparison on each stored event vector at both resolutions. Requiring
1.25 paired standard errors instead of one would have reduced the nine
expansion requests to six. Both named T2-easy requests would have switched
to the starter menu. The staged experiment retains the original rule.

For a separate computational check of the ranking, try one coefficient
at each location, holding all previous coefficients fixed. For sensitivity
\(v_j\) of a **single bound term**, the local least-squares solution
on the other events is

\[
a_{-i}=\frac{\sum_{j\ne i}v_j^\top r_j}
                  {\sum_{j\ne i}\|v_j\|^2}.
\]

Use zero when the denominator vanishes. This follows by differentiating the
quadratic in \(a\). Its optimality is limited to the linearized
single-coefficient problem. The [binding comparison](../scripts/shape_screen/bindings.py)
ranks individual terms by mean omitted-event residual error. It then
recomputes the coefficient using all training events and integrates the
actual nonlinear system with full, half and quarter steps. For each site,
the two menus each contribute one term for this numerical comparison. The
parent remains available. A shared coefficient or process speed uses
a multiplier \(1+\tanh(aH)\) to prevent sign reversal.

| Ranking calculation | Matches the lowest training error in this one-coefficient comparison |
|---|---:|
| Flexible screen | 10 / 18 |
| Individual terms from the starter menu | 13 / 18 |
| Individual terms from both fixed menus | 15 / 18 |

These are exploratory rankings against the same tested terms before checking
scientific constraints. The last ranking sees both menus. It cannot tell us
whether an unknown LLM proposal is worthwhile. The best location in this
comparison need not win after refitting the other coefficients. In a
[separate controlled check](../scripts/shape_screen/controls.py), a single
isolated nonlinear defect at a time was planted in a known coupled system.
Across five input draws the screen located all 20 planted defects,
retained both indistinguishable hidden locations in all five ties, and
correctly chose unchanged or coefficient refit in five controls each.
These are favorable synthetic cases.

### 3. Which improvements survive the original safeguards?

The [independent typed replay](../scripts/shape_screen/audit.py) covered
14 of the 18 nominated models. Four T2-hard parents use a different
transport representation and only received the numerical comparison.
At the 56 supported locations, 112 directions received up to three
step sizes. Nine changes in four variants cleared the existing checks.
Five needed a smaller step. This qualifies them for further investigation.
The calculation alone cannot promote a fitted model.

**An example on canonical T2-easy.** The algorithm selected the insulin
rate. The starter trial added a multiple of the normalized existing
hidden input-response state. It did not add a new pathway. The rare
intervention comparison was identified from the training data. At minute
44 the recorded insulin difference between `train_015` and `train_003`
was 15.992 pmol/L.

| Relative size of edit | Mean NMSE | Insulin difference (pmol/L) | Original response check |
|---|---:|---:|---|
| Parent | 0.01211849 | 15.840 | Pass |
| Full | 0.01206104 | 4.053 | Fail |
| Half | 0.01207554 | 9.946 | Fail |
| Quarter | 0.01209343 | 12.893 | Pass |

The [original rule](../src/autoformalism/research/input_contrast_revision.py)
allows 20% relative error at the largest measured difference and 50%
relative RMSE over the response. The quarter step has 19.38% and 29.91%,
respectively. A seemingly better mean NMSE therefore hides a much worse
intervention prediction. Other supplied signals also change across these
events, so the difference is evidence about prediction and cannot establish
a causal effect of the input.

The [additional audit](../scripts/shape_screen/response.py) compares actual
errors on every previously adequate, informative pair at two integration
resolutions. It reports deterioration when the two new errors both exceed
the two old errors beyond floating-point precision. All three passing T2
changes worsened the same required comparison without improving any of
the other 154 paired comparisons. The six passing T1 changes have gains
and losses on other pairs. Requiring no error to increase on any pair
would remove all nine. The practical recommendation is to retain the
T2 parent, protect high-priority responses explicitly and expose tradeoffs
on other comparisons. No benchmark-specific threshold has been added.

### 4. Can two existing terms succeed when single terms are blocked?

The [protected trial](../scripts/shape_screen/protected.py) uses the
existing definition of a mandatory comparison. A required input varies
in one training event and there is a matching schedule. The output with
the strongest standardized observed difference is selected. Only
informative comparisons the parent already fits adequately are protected
in this additional step. This applied to **one** of 14 replayable models,
canonical named T2-easy. The rule received no event IDs, output names,
intervention times or desired response values.

Let \(e\) be observed minus predicted difference between the events
and \(v\) the change in their predicted difference per unit coefficient.
Use the full series from the intervention onwards and, separately, the
sample where the absolute observed difference is largest. A candidate
with coefficient \(a\) must meet

\[
\|e-av\|^2\leq\|e\|^2
\quad\Longleftrightarrow\quad
a^2v^\top v - 2av^\top e\leq 0.
\]

For \(v\ne0\) the allowed interval has endpoints zero and
\(2v^\top e/(v^\top v)\). A zero derivative imposes no limit. All
intervals contain zero. Projecting the unconstrained least-squares
coefficient onto their intersection therefore solves this one-dimensional
linearized problem exactly. While scoring a correction on an omitted
event, [exclude every constraint involving that event](../scripts/shape_screen/limits.py).
The final calculation uses all training events.

At the selected insulin equation all 27 starter and 36 extra single terms
had constrained optima of zero. The [two-term search](../scripts/shape_screen/tandem.py)
tries every pair within each menu. If two terms have sensitivities
\(p,q\) at the protected peak, move their coefficients in proportion
to \((q,-p)\). This holds the predicted difference fixed at that time
to first order. Require the same direction to protect every designated
peak and limit the step using the full response intervals. Skip zero and
numerically redundant directions. Rank by predicted reduction in average
training NMSE, then simulate the leading pair per menu at the full, half
and quarter step. Recheck the old safeguards, peak error and response
RMSE on both meshes. This solves a restricted local search. Other
directions could also be feasible, and the full ODE is nonlinear.

| Revision at the insulin equation | Training NMSE | Difference at minute 44 | Response RMSE |
|---|---:|---:|---:|
| Parent | 0.01211849 | 15.840 | 0.44551 |
| One term under the old rule | 0.01209343 | 12.893 | 1.12451 |
| Two starter terms | 0.01182817 | 15.840 | 0.44494 |
| Two extra terms | 0.01182900 | 15.840 | 0.44496 |

Both response columns are in pmol/L. Of 351 starter pairs and 630
extra pairs, 201 and 396 respectively had predicted positive reductions
in this local calculation. The larger steps of the two leading pairs
failed at least one check involving disposal. Both quarter steps passed.
The starter pair changed the previous insulin derivative by

\[
\Delta\dot I=-0.985134 X+2.557178 X^2,\qquad
X=\tanh(M/3.208567),
\]

where \(M\) is the existing meal-memory state (autoM0). No new edge
or state was introduced. Compared with the parent, overall NMSE across
outputs fell on 11 training events and was unchanged on five. Mean
glucose NMSE stayed at 0.007117. Insulin NMSE fell from 0.020561 to
0.019902 and disposal NMSE from 0.008678 to 0.008465. The expanded
pair used a sine and a centered Gaussian in the same variable. This
small difference in training errors gives little reason to favor a
specific mechanism. These trials were designed after inspecting the
one-term failure. They are exploratory, with no evidence of generalization
yet. They do not replace the registered forecast.

The practical decision is to distinguish a need for more than one term
from a need for new function families. Where a previously accurate
intervention blocks each term, try a small combination within the
current menu as a control for any LLM expansion.

## Reproduction

Use the same scientific Python environment as the [family study](PHASE_C_FAMILY_EXPANSION.md).
The original sealed input, control and synthetic studies must already exist.
Each experiment checks its parent and writes resumable checkpoints.
Use a fresh output directory for a changed implementation or input.

~~~bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
PUBLIC=artifacts/phase-c-development-final-v2/public
FITTED=output/full-rehearsal-20261220/portable
FAMILY=output/family-expansion-20261220
S=output/equation-choice-20261220
python -m scripts.shape_screen.assemble --root "$S/source" --models "$FITTED" --public "$PUBLIC" --workers 3
python -m scripts.shape_screen.suite --root "$S/suite" --source "$S/source" --public "$PUBLIC" --workers 3
python -m scripts.shape_screen.controls --root "$S/controls"
python -m scripts.shape_screen.matched --root "$S/pilot" --source "$FAMILY"
python -m scripts.shape_screen.delayed --root "$S/timing" --source "$FAMILY" --workers 3
python -m scripts.shape_screen.locations --root "$S/locations" --source "$S/source" --public "$PUBLIC" --archive "$S/suite" --workers 3
python -m scripts.shape_screen.coupled --root "$S/extra" --source "$S/source" --public "$PUBLIC" --archive "$S/suite"
python -m scripts.shape_screen.audit --root "$S/audit" --source "$S/source" --public "$PUBLIC" --archive "$S/suite" --trials "$S/locations" --workers 3
python -m scripts.shape_screen.response --root "$S/response" --source "$S/source" --public "$PUBLIC" --archive "$S/suite" --checked "$S/audit" --trials "$S/locations"
python -m scripts.shape_screen.review --root "$S" --family "$FAMILY"
python -m scripts.shape_screen.protected --root "$S/protected" --source "$S/source" --public "$PUBLIC" --archive "$S/suite"
python -m scripts.shape_screen.tandem --root "$S/tandem" --source "$S/source" --public "$PUBLIC" --archive "$S/suite" --single "$S/protected"
MPLBACKEND=Agg python -m scripts.shape_screen.compare --root "$S" --public "$PUBLIC"
~~~

The HTML and CSV under `review/` describe the original screens and
the single-term diagnostic. The figure and data under `comparison/`
replay the paired trial alongside its single-term counterpart.

### After ACES access is restored

Run the original 11 and four synthetic requests following the
[family study](PHASE_C_FAMILY_EXPANSION.md). Run all of them even where
the screen recommended skipping expansion. This keeps missed opportunities
measurable. The separate two-request batch contains the newly nominated
multi-output rate equations. This arm tests the one-coefficient change
and cannot be pooled with the six-start comparison.

~~~bash
python -m scripts.prompt_20b_transport submit --root "$S/extra/20b"
python -m scripts.prompt_20b_transport status --root "$S/extra/20b"
# After both responses are accounted for
python -m scripts.prompt_20b_transport fetch --root "$S/extra/20b"
python -m scripts.shape_screen.audit --root "$S/proposed" --source "$S/source" --public "$PUBLIC" --archive "$S/suite" --trials "$S/locations" --extra "$S/extra" --workers 2
python -m scripts.shape_screen.protected --root "$S/proposed-protected" --source "$S/source" --public "$PUBLIC" --archive "$S/suite" --extra "$S/extra"
python -m scripts.shape_screen.tandem --root "$S/proposed-pairs" --source "$S/source" --public "$PUBLIC" --archive "$S/suite" --single "$S/proposed-protected" --extra "$S/extra"
~~~

The proposed arm receives the same existing argument set and gain search
as each fixed menu. Invalid or duplicate shapes are recorded. This step
uses cached receipts and cannot submit jobs. A change still needs the
original admission checks and a comparison of actual response errors
before any decision to adopt it.
