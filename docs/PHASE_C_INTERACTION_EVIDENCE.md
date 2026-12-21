# Communicating missing dependencies to a family proposer

## Study plan, 21 December 2026

The [earlier trial](PHASE_C_FAMILY_PROPOSAL_TRIAL.md) asked GPT-OSS-20B
to suggest three mathematical shapes. Its prompt reported errors separately
by coordinate. [Two distinct interactions](PHASE_C_FAMILY_INFORMATION.md)
can give identical summaries. Can evidence about joint effects lead to
better suggestions? Can a suggestion add something useful to the larger
library when we still choose arguments and coefficients by algorithm?

### Information given to the proposer

Start with the current equations, public task and summaries of training
errors. Compare the original fixed-seed prompt against three changes.

1. **Catalog.** List all ten available shapes and ask for three different ones.
2. **Scores.** Also show signed alignments for single arguments and pairs.
3. **Surface.** Also show a fitted curve and a joint rate surface with occupancy
   counts, the stability of each fit, and no numbers in unsampled cells.

Every suggestion goes through the same restricted grammar, at most eight
operations. The algorithm enumerates assignments of dimensionless arguments
and scales 1 and 3. Each addition has the form \(a[H(X,Y)-H(0,0)]\).
Only the prompt changes. The algorithm never branches on a domain, target
name, benchmark identifier, training intervention or simulator equation.
The implementation currently supports scalar output derivatives without
feedback to other states and additive changes to a selected coupled rate.
The simulator generates artificial examples for evaluation only.

Let \(r\) be training observations minus forecasts at post-initial times.
Weight rows by inverse output standard deviation and the inverse square
root of the number of events, outputs and times in that event. Differentiate
the discrete rollout with respect to each added rate coefficient at zero.
Project both residuals and sensitivities off the adjustable parent gain
columns. Keep the parent fixed when the coupled solver does. For the
projected vectors \(e,d\), report

\[
 s={e^\top d\over\|e\|\|d\|}.
\]

The sign indicates the fitted gain direction. The square is the fraction
of the remaining loss that the best single unconstrained gain can remove in
the linearized problem, by minimizing \(\|e-a d\|^2\). Return zero for
vanishing columns. Report the three most aligned single arguments and
pairs, using degrees one through three. A high score alone cannot identify
a causal dependency or ensure accuracy of the nonlinear rollout.

Fit polynomials of total degree up to five in one or two centered,
tanh-compressed coordinates. Use ridge regression on the projected columns
with penalty \(10^{-4}\) times the largest Gram diagonal. Omit one training
event at a time from this small regression, holding the parent and projection
fixed. Compare each single curve with zero and each pair with separate
additive curves. Rank each by total reduction in omitted error divided
by the original projected loss. This diagnostic can be negative or exceed
one. It is conditional on the fitted parent and uses no independent data.
Display the best in each category after refitting on all events. Divide
by the largest absolute value in the occupied grid cells. Very small
residuals produce a status in place of an unreliable profile.

### Comparisons fixed before sampling

* **Replay.** Reconstruct the original 11 scalar prompts, four blind
  controls and two coupled prompts from sealed training records. Require
  exact agreement with the archived requests. Reuse their replies and
  request each new treatment once per case, 51 calls, seed 100, temperature
  0.2. Match the original three-round scalar search, including the fitting
  and integration checks, and the protected single versus paired coupled
  search. Compare adding three suggestions to the starter and to the larger
  library. Report differences against the same library without suggestions,
  the three fixed additions, the previous prompt and catalog alone.
  Count all cases, including unusable replies. Keep the previous model if
  no valid suggestions are available. Report training NMSE, fine-grid replay
  and preservation of the coupled response. The four controls use independent
  simulated schedules after fitting. Keep these panels separate.
* **Transfer.** Construct 12 additional two-input equations by crossing
  \(g(z)=\sin z,\tanh z,\exp(-z^2)\) with
  \(z=X+Y,X-Y,XY/3,X/(1+Y^2)\). Here \(X=3\tanh u,Y=3\tanh v\).
  Use \(\dot y=0.12+0.35u-0.31v-0.45y+0.7[g(z)-g(0)]\), zero start,
  and the existing independent schedule generator and quadrature.
  Generate ten training events with seed 35021. Fit the three affine gains.
  Keep the equation identity and generating law out of each request. Compare
  catalog with surface at temperature 0.8 in three batches, rotating the
  twelve paired seeds 100 through 111 by offsets 0, 4 and 8. This gives
  three paired samples for each equation and 72 calls in total.
* **Primary transfer endpoint.** Fit the affine coefficients and up to three
  added input terms by exhaustive least squares on training rollouts in
  this linear filter. Use the [previous subset solver](PHASE_C_FAMILY_SUBSETS.md).
  Freeze all choices before generating 24 independent schedules with seed
  35022. The primary contrast is fresh-schedule NMSE of the larger library
  plus surface suggestions minus that of the same library plus catalog
  suggestions. Average draws within each equation, then give each equation
  equal weight. Report all twelve paired differences and absolute magnitudes.
  The search cap and solver are common. The number of bindings and hence
  computation can vary. Compare also against the larger library alone,
  three fixed additions, starter plus proposals, and greedy selection.
* **Specificity and reachability.** Reassign each set of surface formulas to
  the next equation cyclically in the same batch, retaining the recipient's
  fitting data. Compare against correctly assigned formulas. A separate
  positive control supplies the true family after selection. Probe whether
  any proposed shape can match it up to a scalar multiple on independent
  arguments, with relative residual at most \(10^{-10}\). This is a numerical
  check. It gives no symbolic equivalence guarantee.
* **Magnitude.** Report the earlier \(10^{-10}\) absolute win/tie convention
  and sensitivity to illustrative absolute and relative thresholds. A small
  difference is a decision about utility, without a statistical equivalence
  claim. Named and obfuscated variants may share numerical data. Draws from
  a common synthetic generator also share schedules. No benchmark validation
  or test outcomes enter this study.

## Secondary specificity check

Added after seeing the pilot proposals, before retrieving any of the 12-law
transfer replies. A single cyclic reassignment could be unusually good or bad.
Use every transfer reply on every other simulated equation in the same draw.
This adds no LLM calls. Never pool the replies, select the best donor or give
a donor's coefficients to a recipient. Fit each menu on the recipient's training
events only. Verify the diagonal and the prespecified cyclic shift against the
primary study. Report the average fresh error with the correct assignment and
with each of the eleven wrong assignments weighted equally. Keep the primary
surface versus catalog comparison above unchanged.

For each prompt style let \(L_{ij}\) denote fresh NMSE on law \(i\) from
suggestions for law \(j\), averaged over the three draws. Report the diagonal
mean minus the off-diagonal mean. A negative difference favors matching.
Repeat on \(L^{\rm surface}-L^{\rm catalog}\) to ask whether adding
interaction evidence makes the suggestions more specific to their recipient.
Also compare the diagonal with the distribution under a uniformly permuted
assignment of the observed proposal sets. These are descriptive comparisons
of a finite matrix. No distribution of scientific tasks is assumed.

<!-- results -->

## Results

**Adding suggestions to a wide search helped on the simulated equations.**
With three proposed forms and up to three terms fitted, the shorter
catalog prompt gave the lowest mean error on 24 new schedules. Showing
the joint rate surface did not reliably improve on the catalog. These
results apply to the tested prompts and mathematical grammar. The
[compact follow-up](PHASE_C_COMPACT_DEPENDENCIES.md) investigates whether
a description of the interaction helps more than a grid.

### Why the original count needs context

A lower normalized mean squared error (NMSE) means a better fit. Against
three fixed additions, the original 20B suggestions gave one lower NMSE,
five numerical ties and five higher NMSEs. All five ties had identical
stored models, including parameters. The median absolute difference was
0.00001694. The largest improvement was 0.00001694 on CSTR-hard,
where the predictions from the two models differed by 0.0151 K RMS and
at most 0.145 K. Two presentations of the same device trajectories
accounted for both absolute losses above 0.001, each 0.002125.

| Tie margin | Lower | Tied | Higher |
|---|---:|---:|---:|
| Absolute 1e-10 | 1 | 5 | 5 |
| Absolute 0.0001 | 0 | 6 | 5 |
| Absolute 0.0005 | 0 | 9 | 2 |
| 5% of reference | 0 | 10 | 1 |

Only one increase exceeded 5% of its reference, from 0.002027 to
0.002287 on a canonical T1-easy variant. These margins illustrate
sensitivity. A scientific equivalence claim would require a justified
tolerance and an uncertainty analysis. The 11 variants share just
six distinct sets of numerical observations.

### Matched training fits

| Library and prompt | Mean training NMSE | Reference | Lower / tied / higher |
|---|---:|---|---:|
| Starter + three fixed | 0.0157264 | | |
| Starter + original | 0.0161833 | three fixed | 1 / 5 / 5 |
| Starter + catalog | 0.0159527 | three fixed | 3 / 5 / 3 |
| Starter + scores | 0.0159632 | three fixed | 3 / 4 / 4 |
| Starter + surface | 0.0158444 | three fixed | 2 / 5 / 4 |
| Wide | 0.0157271 | | |
| Wide + original | 0.0157271 | wide | 0 / 11 / 0 |
| Wide + catalog | 0.0157701 | wide | 0 / 10 / 1 |
| Wide + scores | 0.0157237 | wide | 1 / 10 / 0 |
| Wide + surface | 0.0157271 | wide | 0 / 11 / 0 |

For the CSTR-hard case the catalog proposed `X*Y + sin(X)*tanh(Y)`.
The starter search kept this twice, with different argument assignments.
It reached 0.0005680 compared with 0.0006334 for the three fixed shapes.
With the wide library the greedy search picked a fourth power first and
finished at 0.0006672 with or without this suggestion. On one perturbed
T1-hard variant, the score prompt supplied `exp(-X**2)*(1+Y**2)` and
the final error fell from 0.0039169 to 0.0038793. The direction of every
comparison held when doubling integration resolution.

On the separate coupled T2-easy training task, the wide library with
each of the new prompts chose the original pair of terms. NMSE was
0.0115034. The projected intervention difference was 15.8398 pmol/L
compared with 15.9922 observed. The perturbed parent still lacked an
adequate mandatory response and remained unresolved.

In the separate four-control pilot, catalog supplied the withheld
interaction `X/(1+Y**2)` on attenuation. The estimated gain was
0.40000018 for a true 0.4. With the starter search, new-schedule error
fell from 0.09896 with three fixed shapes to 2.64e-13. With the wider
search the corresponding values were 4.14e-5 and 7.22e-13. Neither rich
prompt recovered this term. Every wide search on the oscillatory case
scored 0.014276. The estimated signed scores of the two systems for
`X*Y**2` were -0.959 and -0.927. They provide strong evidence for a
dependence and weak evidence for a unique formula.

### Twelve simulated equations with terms hidden from the proposer

Each number averages three paired draws per equation, then weights
equations equally. The first two error columns use exhaustive subset
search. The last one uses a greedy search on the same candidates.

| Library | Training | New schedules | Median across laws | Greedy on new schedules |
|---|---:|---:|---:|---:|
| Starter + three fixed | 0.064867 | 0.143669 | 0.063169 | 0.142986 |
| Starter + catalog | 0.051913 | 0.119880 | 0.038765 | 0.122169 |
| Starter + surface | 0.044973 | 0.093995 | 0.051661 | 0.101003 |
| Wide | 0.011119 | 0.024649 | 0.007072 | 0.025860 |
| Wide + catalog | 0.010110 | 0.021511 | 0.007019 | 0.023824 |
| Wide + surface | 0.010558 | 0.022418 | 0.007072 | 0.024484 |

The catalog lowered the wide mean by 12.73%, with nine lower errors,
two ties and one higher error. The surface lowered it by 9.05%. Both
improved the mean in each draw and after omitting any one equation.
The library alone offered 707,400 subsets across the 36 fits. The
catalog and surface expansions offered 1,562,356 and 1,527,658
respectively. All had the same three-term cap. The extra search is
a substantial part of their cost.

The primary difference, surface minus catalog, was +0.0009074.
Surface was lower on six, tied on one and higher on five. Removing one
equation at a time gave mean differences from -0.0008231 to +0.001726.
The largest change was +0.01994 on `exp(-(X-Y)**2)`. Two replies in the
first surface draw proposed that exact expression for other equations.
This motivates checking which suggestions belong to which equation.

| Wide addition | Own suggestions | Mean of other 11 | Own minus others | Own lower |
|---|---:|---:|---:|---:|
| Catalog | 0.021511 | 0.023275 | -0.001765 | 10 / 12 |
| Surface | 0.022418 | 0.022267 | +0.000151 | 7 / 12 |

The own-assignment advantage of the catalog had the same sign in all
three draws. One law accounted for about 65% of that advantage. Moving
to surface clues changed the difference by +0.001916. The random
permutation standard deviation of the paired comparison was 0.002339.
For the starter alone the corresponding own-minus-other differences
were +0.025949 and +0.012454. These 432 assignment trials suggest that
general-purpose suggestions can help, even if they were generated for
other equations. There is limited evidence for matching to a specific law.

### Separating functional form and scale

At scales 1 and 3, none of the 72 calls contained the full hidden law
up to one multiplier. With the actual form supplied separately, the
largest new-schedule error was 7.48e-17. A closer look at seed 110
found a surface proposal of `sin(X*Y)` for `sin(X*Y/3)`. The runtime
uses a common scale on both coordinates. Multiplying each unit-scale
coordinate by the square root of three gives the needed factor of three
inside the sine. Neither available scale can do this.

We ran a separate exploratory test with at most one term from each set
of suggestions and one continuous common input scale between 1 and 3.
For each admissible assignment, refit the affine gains and term multiplier
by least squares at nine trial scales. Refine the best interval by bounded
scalar minimization, then choose on training error. This is a local search.
It has a larger fitting budget than the two-scale comparison.

The selected scale for that sine product was 1.73205077. Its new-schedule
error fell from 0.003245 to 4.99e-17. This was the only case below 1e-12
among the 72 replies. The mean improvement was 0.50% for catalog and
0.34% for surface. Three cases in each arm deteriorated on new inputs.
Fitting scale can recover a correct dependence that a fixed grid missed.
It does not resolve most remaining errors.

### Reproduction and limits

The four ACES jobs 2592769, 2592773, 2592779 and 2592780 completed
123 new calls with 430,419 tokens. Of the 51 new pilot calls, 49 gave
usable replies and 146 of 153 slots passed the grammar. The two
missing replies reached the token cap. In the transfer panel all
72 calls were usable, with 215 of 216 slots accepted. The original
17 requests came from the saved study. Training choices and independent
simulations were kept separate. No benchmark validation data, benchmark
test data or earlier test scores entered these runs.

Using the prior public training snapshots, fitting records and cached
20B replies, the CLI below verifies the receipts and resumes the study.
If reproducing in an empty directory, use the submission and fetch step
in the next paragraph after preparing the prompts. A new GPU run can
change individual replies even with the same seeds.

~~~bash
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
FAMILY=output/family-expansion-20261220
S=output/equation-choice-20261220
PUBLIC=artifacts/phase-c-development-final-v2/public
U=output/20b-interaction-evidence-20261221
P=scripts.interaction_evidence
python -m "$P.stage" --root "$U/pilot" --family "$FAMILY" --screen "$S" --public "$PUBLIC"
python -m "$P.transfer" --root "$U/transfer"
for step in reference new controls; do
    python -m "$P.pilot" "$step" --root "$U/pilot" --family "$FAMILY" --screen "$S" --public "$PUBLIC"
done
python -m "$P.selection" --root "$U/transfer" --workers 3
python -m "$P.forecast" --root "$U/transfer"
python -m "$P.specificity" --root "$U/transfer" --workers 3
python -m "$P.argument_scale" --root "$U/transfer" --workers 3
for setname in pilot transfer; do
    python -m "$P.audit" "$setname" --root "$U" --family "$FAMILY" --screen "$S"
done
python -m "$P.report" --root "$U" --include-transfer --scales
~~~

The prompt directories are `$U/pilot` and `$U/transfer/round-{0,1,2}`.
For a single directory `D`, `python -m "$P.aces" status "$D"` checks the
remote ACES cache. Use `submit` only for a new manifest and `fetch`
after completion. The launcher refuses to repeat a submission intent.

The audit digests begin with `fc0fc07b106070ee` and `7782e58fd7dc1baf`.
The reassignment and continuous-scale receipts begin with
`fc81b32cb41f3409` and `02bcdab0332461e4`. The compact follow-up
has its own input and evaluation records.
