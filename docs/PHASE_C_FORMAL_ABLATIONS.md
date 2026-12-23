# What improved the frozen models?

23 December 2026 · Milestone 3 · `formal-controls-1`

**Adding equation terms accounts for most of the observed validation gain.**
After two expansion rounds, mean validation NMSE was 0.009903. A longer
refit of the same initial equations reached 0.011009. That is a 10.05%
reduction at similar realized optimizer counts, 5,675 versus 5,625.
The frozen policy also attempts intervention repairs. Its NMSE was
**0.009896**, reproducing the official evaluation.

[Protocol](PHASE_C_FORMAL_ABLATIONS_PLAN.md) ·
[Primary registration](PHASE_C_FORMAL_FREEZE.md#planned-comparisons) ·
[Official validation](PHASE_C_FORMAL_VALIDATION.md) ·
[Reproduction](../scripts/formal_ablations/README.md) ·
[Receipts](../configs/phase_c_ablation_receipts_v1.json)

## Design and denominator

We registered six questions before primary validation and specified the
detailed controls after seeing its summary. These are descriptive
development comparisons. The test split remains closed. The primary method,
formal interpretations, constructed parents, fallbacks, schedules and scoring
rules stayed fixed. Each policy made one recommendation per presentation,
using training alone. The experiment never selects a different policy for
each variant.

The 28 presentations share 16 numerical training panels. Every policy
forecast all 108 validation events. Each contributed 156 output histories
and 48,720 scored samples after time zero. All 1,296 forecasts used the
selected model, with zero failures and zero fallbacks. A separate comparison
exhausted the finite graph menus available on 24 presentations.

A target's NMSE divides its mean squared error after time zero by the
population variance of all its training observations, including starts.
We average targets within event, events within presentation, then
presentations. We also average within numerical panel first to avoid
overweighting repeated descriptions. A material difference exceeds
both 0.0001 and 5% of the smaller NMSE. This tolerance is a reporting
convention. It carries no statistical significance level.

| Revision policy | Training NMSE | Validation NMSE | Equal-panel validation | Features / 574 | Responses / 108 | Terms added | Evaluations |
|---|---:|---:|---:|---:|---:|---:|---:|
| Constructed parent | 0.009981 | 0.011031 | 0.009661 | 465 | 96 | 0 | 0 |
| First eight refit slots | 0.009897 | 0.011011 | 0.009644 | 465 | 96 | 0 | 2,367 |
| Longer refit, fixed equations | 0.009896 | 0.011009 | 0.009642 | 466 | 96 | 0 | 5,625 |
| Through equation expansion | 0.008928 | 0.009903 | 0.008674 | 471 | 98 | 21 | 5,675 |
| Also allow focused refitting | 0.008928 | 0.009901 | 0.008673 | 471 | 98 | 21 | 6,439 |
| **Frozen, including graph repair** | **0.008911** | **0.009896** | **0.008668** | **471** | **98** | **23** | **7,979** |
| Remove individual feature protection | 0.008856 | 0.009837 | 0.008616 | 471 | 98 | 25 | 7,227 |
| One additional pass | 0.008802 | 0.009816 | 0.008598 | 471 | 98 | 26 | 13,277 |
| 20B alone in round 1 | 0.009236 | 0.010346 | 0.009062 | 470 | 96 | 17 | 6,925 |
| Library and 20B in round 1 | 0.008911 | 0.009896 | 0.008668 | 471 | 98 | 23 | 7,960 |
| 20B alone in round 2 | 0.009077 | 0.010039 | 0.008793 | 471 | 96 | 21 | 6,875 |
| Library and 20B in round 2 | 0.008911 | 0.009896 | 0.008668 | 471 | 98 | 23 | 7,973 |

Terms and objective evaluations are **totals across 28 models after
construction**. The parent already includes fitting. The frozen method
added at most three terms and one state to any one model. The longer refit
and frozen policy each allow up to 20 attempts per model. The equation
checkpoint stops after at most 14. Their actual costs differ. Counts
exclude construction, expression ranking, checkpoint audits, forecast
verification and generation. Charging reused work to each policy makes the
counts comparable as standalone runs.

## How much did revision help?

- From the parent to the frozen policy, validation NMSE fell **10.29%**.
  Thirteen presentations improved materially, 15 tied and none worsened.
  With no tolerance the counts were 20, 5 and 3. At the event level 35
  improved, 71 tied and two worsened. The two regressions came from
  presentations of the same hard alien-device panel.
- With equal panel weights, six improved, ten tied and none worsened.
  The easy alien device and perturbed T1-hard contributed **88%** of
  the headline reduction. Removing any one panel left the equal-panel
  difference between −0.001060 and −0.000371.
- The fixed-equation refit improved only 0.20% relative to the parent.
  Relative to that longer refit the frozen policy improved 10.11%, with
  11 material improvements and 17 ties. By the equation checkpoint,
  99.4% of the net parent-to-final mean reduction was already present.
  That fraction describes this sequence. It cannot identify separate
  causal contributions of interacting stages.

### How much does the roster matter?

As a [post-hoc sensitivity check](../scripts/formal_ablations/sensitivity.py),
we omitted each of the 16 panels and each of the 120 pairs in turn.
Each omission removes every presentation of a numerical panel together.
The table shows the **smallest percentage reduction** in equal-panel
mean NMSE under each choice. The denominator is the reference mean on
the retained panels. A negative number means the alternative was worse.

| Reference → alternative | All panels | Omit one | Omit two | Lower error after two omissions |
|---|---:|---:|---:|---:|
| Parent → frozen | 10.28% | 6.59% | 2.44% | 120 / 120 |
| Longer refit → equation expansion | 10.04% | 6.14% | 1.94% | 120 / 120 |
| Longer refit → frozen | 10.10% | 6.25% | 2.06% | 120 / 120 |
| Frozen → one extra pass | 0.81% | −0.02% | −0.07% | 106 / 120 |

For an unscaled difference, let \(d_i\) be the alternative minus reference
NMSE on each of \(n\) panels, ordered from lowest to highest. Any mean over
\(n-k\) retained panels lies between the means of the first and last
\(n-k\) entries. Each bound is attained by deleting the opposite extreme.
We checked the enumeration against these bounds. For relative changes the
denominator varies, so we computed each ratio separately. These overlapping
subsets describe the fixed predictions. They are neither independent
replications nor simulations of training with less information.

### Example of equation expansion

For the functional description of the easy alien device, \(y=v01\),
\(a=v02\), \(b=v03\), \(u=u01\). The fitted parent used two latent
states \(z,w\). In solver time the rounded output equation changed from

\[
y'=0.06937-0.09363y-0.25731a-0.66119b-7.44975u+z+w
\]

to

\[
y'=0.09430-0.13558y-0.28362a-0.66415b-7.47132u+z+w+D_1+D_2.
\]

The final latent equations were \(z'=0.29083a-0.37109z\) and
\(w'=80.841u-9.74424w\). The two new terms were

\[
\begin{aligned}
X &= \tanh(y/11.204), & Y &= \tanh((z+0.03698)/2.79934),\\
V &= \tanh((z+0.03698)/2.56119), & W &= \tanh(b/3.91833),\\
T &= -3(X+Y+XY),\\
D_1 &= -0.29160\{\log(1+e^T)-\log 2\}, &
D_2 &= 0.03783\tanh\!\left(\frac{5V}{1+9W^2}\right).
\end{aligned}
\]

The algorithm introduced a nonlinear interaction between output and memory,
then a memory effect attenuated by a supplied signal. Validation NMSE
fell from 0.070184 to 0.059856. The fitted dependence is a predictive
hypothesis. This result alone cannot identify the underlying mechanism.

### What did editing the graph contribute?

Sixteen presentations triggered focused refitting. One recovered without
a graph change. Of the remaining 15, two retained a new path, the named
and masked descriptions of perturbed T1-easy. In the named case a filtered
meal input \(h\) with \(h(0)=0\) and

\[
h'=0.08715\,(u_{\rm meal}/30-h)
\]

contributed \(+0.47077h\) to an existing latent derivative. Both
presentations together gained four complete training response matches.
The graph step reduced mean validation error by 0.052% relative to stopping
just before graph edits. No presentation crossed the material threshold.
The validation schedules had no eligible designated rare responses.

## What did protecting trajectory features buy?

Relative to the parent, the frozen policy gained nine complete training
features and 22 response matches with no losses. Validation gained six
complete features and two response matches, again with no losses.
Individual validation criteria gained 12 and lost five. Isolated
comparisons remained at 34 of 36. The separate double-peak ordering
diagnostic fell from **21 to 17 of 32**. All four lost checks occurred
on presentations of canonical T1. On named T1-easy `val_002` the
predicted turning times changed from 95, 99, 145 to 95, 99, 144. Both
curves had two peaks. At the first two measured turning times, 81 and 97,
the revised forecast rose from 224.87 to 225.64, missing the measured dip.

Removing the individual feature veto retained the other checks. Against
the parent it gained eleven complete training features but lost ten.
Against the protected policy it gained two and lost ten. On validation it
improved six presentations materially, tied on 22, gained four individual
criteria and changed no complete feature or response decisions. Its lower
mean validation NMSE and higher risk of losing training features illustrate
a tradeoff. Two distinct training examples show why.

- On named canonical T2-hard `train_010` the measured insulin peak came
  at minute 151. The protected model predicted 150 and the other model 202.
  The latter had slightly **lower** insulin NMSE.
- On named perturbed T2-easy, the measured insulin difference at minute
  44 of `train_015` minus `train_003` was 15.19 pmol/L. The estimates were
  1.69 with protection and 15.17 without. Waveform RMSE fell from 2.908
  to 0.360. Two supplied auxiliary histories changed as well. The first
  divergence occurred earlier, when predicted rises of 12.0105 and
  12.0031 on `train_009` straddled the 12.0096 cutoff. The later search
  produced different candidates. The protected run never saw an adequate
  version of this final repair on its own path.

## What did GPT-OSS-20B contribute?

We changed the menu for one round at a time. When the first round
changed, the next deterministic round and the response policy ran from
the resulting model. The second-round comparison shared its entire
prefix. Each menu could use three slots. Replaying the original menu
reproduced all 56 original decisions with 168 fitted trials.

The 56 sites required **38 distinct requests**. Fourteen returned usable
answers and 24 exhausted the 3,584-token generation allowance without a
final answer. The 38 requests used 187,210 tokens in all. We did not
resample failures. After accounting for shared replies, 18 sites had usable
answers. In the subset of 42 sites selected by the earlier training trigger,
15 had usable answers.

| Against the frozen library | Sites | Usable answers | Material lower / tied / higher | Same comparison on sites with usable answers |
|---|---:|---:|---:|---:|
| 20B alone, first round | 28 | 7 | 1 / 20 / 7 | 0 / 7 / 0 |
| 20B alone, second round | 28 | 11 | 0 / 26 / 2 | 0 / 11 / 0 |

Every material difference arose where the proposer left the round empty.
The split by answer availability is exploratory and subject to selection.
It documents a generation limit. It cannot rank mathematical creativity.

Across the two swaps, 51 new operations reached fitting, 33 passed at
least one checkpoint and one survived in a final model. On masked canonical
T2-easy the second round added \(0.028529\tanh(T)/(1+T^2)\) with
\(T=-3X+3Y\), where the runtime chose the scaled latent and supplied
arguments. Validation NMSE moved from 0.005115 to 0.005149, a tie.
When the two menus competed, 12 new 20B additions reached fitting, eight
passed checkpoints and none survived. Both combined policies reproduced
every frozen forecast. This experiment makes no claim about an adaptive
LLM at every round or a larger generation budget.

## Is another pass worthwhile?

Fifteen presentations qualified and six changed. Training gained eleven
complete features and five responses. The additional pass used 5,298
evaluations, **66.4% more** than the primary. Mean validation NMSE fell
0.81% with no change in complete features or responses. The only material
gain was masked perturbed T2-easy, from 0.010180 to 0.007874. Excluding
that panel slightly reverses the equal-panel mean gain. Keep the registered
stopping rule for the primary comparison.

## What could we exclude before fitting?

For each available graph menu we compared two orders of applying the
same restrictions. Early screening skipped **130 of 508 fits** (25.6%).
Forty-four violated public constraints alone, 83 violated training
constraints alone and three violated both. The additional numerical error
bound excluded no further models. Both orders admitted exactly the same
368 fitted candidates and agreed on the best loss and ties. Ten other
candidates failed later checks.

Objective evaluations fell from 16,720 to 12,056. Including screening and
verification, CPU time was 141.30 versus 102.03 seconds. This measures
work on the finite menus with one common numerical start per candidate.
Four presentations used other construction routes. The primary shortlists
candidates before more expensive fitting. These savings do not estimate
an end-to-end runtime reduction. The training contradictions are conditional
on the equality assumptions and allowance in the [design](PHASE_C_FORMAL_ABLATIONS_PLAN.md).

## Evidence limits and checks

All 336 recommendations were fixed before the comparison forecasts, and
all those forecasts were stored before scoring. The primary replay exactly
matched the official predictions. Recomputing errors independently gave
a maximum absolute NMSE gap of \(5.56\times10^{-17}\). A second Runge–Kutta
scheme checked 102 distinct model and schedule records across all 336
assignments, with maximum discrepancy \(2.47\times10^{-7}\) training SD
or less. This checks numerical consistency under the supplied equations.
It does not establish optimal fitting.

The frozen method represented the declared structural paths on all 28
presentations. The scientific judgments remained unresolved. The supplied
tasks do not give a calibrated observation-error model. Forecast accuracy
and structural compliance alone cannot yield a posterior probability that
a scientific requirement is correct.
