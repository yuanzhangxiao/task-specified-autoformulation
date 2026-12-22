# From public tasks to protected models on all 28 variants

22 December 2026 · [Primary protocol](PHASE_C_PROTECTED_REHEARSAL_PLAN.md) ·
[Code](../scripts/protected_rehearsal) · [Freeze status](PHASE_C_FREEZE_STATUS.md)

**Every public task produced a model.** All 408 events and 600 target
trajectories were simulated from their permitted initial observations,
supplied histories and inputs. No fallback was needed. Revision reduced
mean training NMSE by 9.39% and kept all 2,904 individual feature tests
and all 2,144 intervention comparisons passed by the starting models.
In a [separate follow-up](#using-both-changes-together), protecting the
best expansion's gains while simplifying it and giving the optimizer the
final worst-event limits reduced error by 10.96% from the same start.
That policy used six more terms across the suite than the primary rule.

This measures reproduction of the training data. We used all training
events for fitting and model selection. We never used official validation
or test outcomes. Earlier development on these tasks informed the design.
The study cannot establish generalization, a causal discovery or a unique
equation.

## What was automatic

We ran the [public constructor](PHASE_C_FULL_TRAINING_REHEARSAL.md) in
a new directory. Each task supplied only `proposer_prompt.txt` and
`train.json`. No previous model, simulator equation, hand-selected event,
target, diagnosis or coefficient was supplied. The existing reader and
mathematical library are human-designed. The constructor chose the starting
graph and its equations. Some upstream options are saved intermediate
fits from **this** construction. The [earlier comparison](PHASE_C_COUPLED_REVISION_RESULTS.md)
motivated using deterministic expansion. No new LLM calls were made.

The new revision code operates on compiled graph roles, lawful edits,
model sensitivities, training residuals and measured comparisons. Task names
and example IDs are used for reporting. There is no per-benchmark branch
in the new revision or optimizer rules.

1. Commit successful coefficient refits before considering more terms.
   Preserve successful responses, signs, event and output limits. Also
   protect captured peak and trough levels, timing, swings and end levels.
2. Search two rounds of coupled equation edits. Compare all admitted
   checkpoints to the same best error. Choose the least additional
   complexity within `max(0.0001, 0.05 × best NMSE)` of that minimum.
   The order is added states, links, terms and mathematical operations,
   then lower NMSE. This does not minimize the size of the original graph.
3. Find one remaining inadequate informative input response per variant,
   prioritizing a failed rare intervention. Compare whole waveforms and
   errors at the observed extreme. Attempt a focused refit. If necessary,
   generate and rank direct and filtered input paths that can reach the
   affected output. Reject a proposed repair that loses an earlier success.
   Keep the current model when the search fails.
4. Issue one choice for all schedules of each variant. Remove future
   target measurements, replay the exported models independently and
   score every event. A numerical forecast can coexist with an unresolved
   scientific assessment.

The cap after initial construction was eight refitting attempts, six
equation attempts, two focused refits and four graph attempts per variant.
Each had up to 36 objective or Jacobian calls. We used 479 of at most
560 attempts, 7,999 calls and 872 checked points. The archive lists
integration work, numerical screens, initial construction, timing and
sensitivity queries separately. Counting a checked point as a fit would
overstate the fitting budget.

## Primary results

The NMSE for one output on one event is its rollout MSE after the initial
sample divided by the target's pooled training variance. Average over
outputs, then events, then presentations. A practical change must exceed
both 0.0001 and 5% of the smaller NMSE.

| Stage | Mean NMSE | Added terms | Features / 3,787 | Adequate contrasts / 2,308 | Reversals / 129 |
|---|---:|---:|---:|---:|---:|
| Starting model | 0.010014 | 0 | 2,904 | 2,144 | 73 |
| Coefficient refit | 0.009929 | 0 | 2,912 | 2,144 | 73 |
| Lowest-error admissible expansion | 0.008895 | 48 | 2,932 | 2,162 | 76 |
| Simplest within the error margin | 0.009082 | 13 | 2,919 | 2,159 | 73 |
| **Final primary** | **0.009074** | **14** | **2,920** | **2,162** | **73** |

The 14 additions comprise 13 equation terms and one filtered route.
The latter adds one dynamic state and two links. The table shows successive
decisions within a single pipeline. The lowest-error expansion is provisional.
The simplicity rule protects earlier committed fits, so some new provisional
successes can disappear. The number of recurring peak or dip errors
fell from 241 to 228. For 529 unique interior maxima, mean absolute timing
error changed only from 9.00% to 8.97% of event duration.

| Unit of comparison | Starting NMSE | Final NMSE | Materially lower / tied / higher |
|---|---:|---:|---:|
| 28 public presentations | 0.010014 | 0.009074 | 11 / 17 / 0 |
| 16 distinct numerical sets | 0.008769 | 0.007947 | 6 / 10 / 0 |
| 408 training events | 0.010990 | 0.009958 | 100 / 303 / 5 |

Numerically, 22 variant means were lower and six were unchanged. At the
event level 243 improved, 80 were unchanged and 85 worsened. Four
presentations of two numerical sets accounted for 82.9% of the total
mean improvement. Individual comparisons reuse events. The counts are
descriptive and should not be treated as independent statistical trials.

### What happened to the missed interventions?

Eleven variants had no remaining informative miss. Of 17 nominations,
one was repaired by refitting and one by a new graph path. Ten still
missed the requested response in every attempted fit. Five met the
response criterion on both integration grids but violated a different
protection. The response gate requires relative waveform RMSE at most
50% and relative error at the observed extreme at most 20%, as well as
the inherited checks. These are engineering tolerances.

- **v04, anonymous perturbed T1-easy.** On `train_008 − train_002`
  the measured difference at minute 131 was 42.46. Combining direct
  and filtered paths reached 34.86 but lost a peak timing check elsewhere.
  The accepted edit changed 33.47 to 34.60. Writing \(q\) for the upstream
  state and \(u\) for the public driver, the new part was
  \[
    \dot z = 0.0871454(u/30-z),\quad z(0)=0,\qquad
    \dot q = f_{\rm old}+0.470762z .
  \]
  The output rate already contained \(+q\). Some existing coefficients
  were refitted. The new route alone need not explain the fit.
- **v18, named version of the same numerical set.** The algorithm
  nominated a different pair at minute 186. It moved 29.05 to 29.87
  against 36.93 observed by changing coefficients alone.
- **v22, named perturbed T2-easy.** At minute 44 the forecast difference
  was 1.69 against 15.19 pmol/L. A rejected checkpoint reached 15.17 and
  lowered mean NMSE from 0.0086203 to 0.0085778. On `train_005` the insulin
  NMSE rose from 0.07761 to 0.07946 and the disposal NMSE from 0.04350 to
  0.04698. Both violated the limits on the worst event for their output.
  This gives a reason to keep looking. It does not prove the graph wrong.

On named canonical T2-easy the starting and final models reproduced the
rare insulin response, with a final **15.91 against 15.99 pmol/L**. The
omitted information in weaker variants still matters. Only 5 of 8
designated rare responses passed. Across every scored output associated
with those interventions, 9 of 20 passed and only 4 of 8 interventions
passed on every output.

### Numerical agreement and mechanism evidence

Of 690 contrasts with unchanged auxiliary histories, 672 passed before
and after revision. With concurrent auxiliary changes the count rose
from 1,472 to 1,490 of 1,618. **All 18 gains were in this second group.**
Among initially passing contrasts, 466 waveform errors increased while
remaining within tolerance. Passing protects a threshold.

We crossed input histories with auxiliary histories after model selection.
With auxiliaries fixed, the final v04 response was only 1.77–1.81, and the
v18 response was about −0.63. A correct contrast can therefore coexist with
a weak or reversed input effect. For v20 the corresponding input sensitivity
was 16.09 against the combined difference 15.91. Of the hypothetical
comparisons, 42 in v08 were unresolved at each inspected stage because
the mixed schedule violated the domain of another output. None of these
mixed schedules has measured outcomes. These queries test model dependence,
not physiological causality.

## Separate controls

### Do individual feature guards help?

The [paired ablation](PHASE_C_PROTECTION_ABLATION.md) ran the same search
under the same caps, hiding only the new individual feature checks. The
older domain, reversal, intervention and error checks remained in force.

| Policy | Mean NMSE | Newly captured | Previously captured and lost | Attempts | Calls |
|---|---:|---:|---:|---:|---:|
| Earlier guards | 0.009027 | 18 | 27 | 479 | 7,286 |
| Primary | 0.009074 | 16 | 0 | 479 | 7,999 |

Eight variants changed. On v17, `train_015`, the measured fall between
minutes 81 and 97 was 1.359. The initial fit predicted 1.344. The unprotected
choice gave 0.230 and the protected choice gave 0.788. The latter passed the
factor-of-two criterion but still underestimated the drop. At its own
extrema its fall was 1.280. Looking at its own extrema alone could conceal
a timing error.

### How much complexity do provisional gains require?

The [finite comparison](PHASE_C_SIMPLIFICATION_AUDIT.md) examined all 369
admitted checkpoints including the current refits. Of these 285 were in
the error band. Requiring the signs, adequate responses and captured
reversals of the lowest-error expansion increased the minimum from 13 to
17 terms. Requiring its individual features too increased it to 19.
These are exact minima in the recorded shortlists only.

We [repeated the response step](PHASE_C_SIMPLIFICATION_CONTINUATION.md)
on all five changed branches, reusing unchanged branches. The alternative
kept both existing repairs and required 479 attempts and 8,018 calls
under the same limits. After response repair it used **20 added terms**,
kept **76 reversals**, passed **2,165 contrasts** and reached mean NMSE
**0.008916**. It gained 15 feature passes relative to the primary and
gave up two, both presentations of one observed peak. It retained every
starting success. The primary comparison remains unchanged.

### Does showing the optimizer the final constraints help?

[Orion's solver comparison](PHASE_C_RESPONSE_ALIGNMENT_CONTROL.md) passed
the committed worst-event limits to the optimizer. Both solvers received
the same 91 opportunities at the original simplified choices, with the
same coordinates, initial points, bounds, graph offers and evaluation
caps. Each supplied 273 checked points. The original used 2,351 calls
and the aligned version 2,532. Fully admissible points increased from 3
to 13. Successful repairs increased from 2 to 3 out of 17.

The additional success, v08, used a coefficient refit. The minute-44
difference increased from 10.735 to 12.714 against 15.191 observed. With
both auxiliary histories held fixed in turn, the driver effect increased
from 11.09 to 13.07. Relative waveform error fell from 36.9% to 31.1%.
All worst-event NMSEs improved, but mean variant NMSE increased from
0.014828 to 0.014834. The other two responses still failed. One worsened.
The designated rare response count increased to 6/8, but full coverage
remained 4/8.

## Using both changes together

The [joint protocol](PHASE_C_JOINT_RESPONSE_PLAN.md) was committed after
the two controls and before the joint run. We reused the common public
construction and equation shortlists, then ran simplification, diagnosis,
ranking, response fitting and graph revision again. The procedure could
see only the earlier stages when selecting from the shortlist. It never
chose which solver to use for an individual task.

| Whole-suite policy | Mean NMSE | Added terms | Features | Reversals | Adequate contrasts | Repairs | Attempts | Calls |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| Primary | 0.00907379 | 14 | 2,920 | 73 | 2,162 | 2/17 | 479 | 7,999 |
| Keep expansion gains | 0.00891609 | 20 | 2,933 | 76 | 2,165 | 2/17 | 479 | 8,018 |
| Aligned solver | 0.00907400 | 14 | 2,921 | 73 | 2,163 | 3/17 | 479 | 8,180 |
| Both changes | 0.00891630 | 20 | 2,934 | 76 | 2,166 | 3/17 | 474 | 7,956 |

**The gains coexist.** The joint result kept the five changed simplification
choices and recovered the same three responses as the aligned solver.
The two changes helped different variants. We have no evidence of synergy.
Early stopping at the first successful refit on v08 saved five attempts
relative to testing all the primary solver's offers. Across the 28 tasks
the joint policy used one additional state and two links. Fifteen tasks
needed no terms beyond the initial model. The three repairs concern two
distinct sets of numerical data.

| Benchmark group | Presentations | Initial NMSE | Primary NMSE | Joint NMSE | Joint contrasts passed | Joint terms added |
|---|---:|---:|---:|---:|---:|---:|
| T1 | 8 | 0.004403 | 0.002890 | 0.002890 | 697/704 | 12 |
| T2 | 8 | 0.008036 | 0.007742 | 0.007735 | 1,051/1,120 | 2 |
| CSTR | 4 | 0.000228 | 0.000225 | 0.000225 | 120/120 | 0 |
| Alien device | 4 | 0.044932 | 0.041970 | 0.040882 | 298/364 | 6 |
| Detention | 4 | 0.0000575 | 0.0000575 | 0.0000575 | No matched pairs | 0 |

These labels group results for presentation only. Counting each numerical
set once gave mean NMSE 0.008769 initially, 0.007947 under the primary rule
and 0.007809 with both changes. Relative to the initial model, 11 of the
28 presentations improved materially under the joint policy and 17 tied.
Of the 408 events, 120 improved materially, 283 tied and five worsened.

**What the averages hide.** All 28 primary and joint variant means are
within the practical margin of each other. Joint predictions improved
materially on 22 events and worsened on six relative to the primary.
Two presentations of the same easy device account for 93.9% of the
additional mean gain. On that device the joint model recovered a reversal
on `train_015` but missed the peak level on `train_010`. Against 3.810
observed, the starting model gave 4.894, the primary gave 4.496 and the
joint model gave 4.683. The allowed deviation was 0.762. The two lost
features relative to the primary are both presentations of that peak.
All starting successes survived.

**Three repaired responses still leave fourteen misses.** For v08 the
joint model met the designated insulin response. On the same intervention
the glucose waveform error relative to the observed difference rose from
280% to 294%. Disposal improved from 66% to 54% and still missed the 50%
limit. Across the suite the joint rule captured six of eight designated
rare responses, ten of twenty associated output responses and four of
eight interventions on every output. All 22 newly adequate comparisons
relative to the starting models involved changing auxiliary signals.
The 690 comparisons with fixed auxiliary signals stayed at 672 passes.
The tested models explain some additional observations, while the data
still leave open which input or auxiliary signal accounts for the effect.

**A missed dip can escape the intervention check.** On v21, named
canonical T2-hard, the combined model scored 0.003626 and passed all
112 informative intervention comparisons. It also passed the timing check
for the main glucose peak on 12/12 applicable events and the main insulin
peak on 13/14. Yet it retained only two of seven measured insulin
peak–dip–peak patterns. Four forecasts had two peaks, and only two also
fell then rose at the three measured times. On `train_003` the highest
insulin peak was predicted at minute 98 against 101. Between minutes 38
and 46 the data fell by 1.52 pmol/L while the forecast rose by 10.09.
The graph search had no failed intervention to nominate here. Protecting a
previously captured pattern and finding a missing one are separate tasks.

This event is also the comparator in the rare infusion pair. At minute 44
the two errors cancel almost completely.

| Insulin at minute 44, pmol/L | Observed | Fitted | Error |
|---|---:|---:|---:|
| With infusion, `train_015` | 245.50 | 259.25 | +13.75 |
| Without infusion, `train_003` | 229.51 | 243.25 | +13.74 |
| Difference | 15.99 | 16.00 | +0.01 |

Using the [paired error decomposition](PHASE_C_PAIRED_LEVELS.md)
on minutes 30–300 gives a level RMSE of 7.21 pmol/L and a difference
RMSE of 0.46 pmol/L. Across the suite, 743 of the 2,166 passing
comparisons included a measured peak–dip–peak pattern on at least one
side, with all three times inside the comparison window. In 296 of those
743 comparisons at least one such pattern failed the reversal check.
Count each comparison once even if both sides missed. These comparisons
reuse trajectories, including repeated presentations. This is a descriptive
diagnosis conducted after selection.

### What did graph changes add beyond refitting?

We can replay two earlier stopping points without fitting any new candidates.
Before the focused step, use the joint decision's `start_report` for every
variant. For refitting alone, substitute `report` only where the outcome
was `refit_repaired`. A successful refit already stops the procedure. Both
comparisons therefore exclude graph fits and leave their budgets unused.

| Stop after | Mean NMSE | Features passed | Adequate contrasts | Repairs | Attempts | Solver calls |
|---|---:|---:|---:|---:|---:|---:|
| Simplification | 0.00892411 | 2,932 | 2,162 | 0 | 388 | 5,648 |
| Focused refitting | 0.00892516 | 2,933 | 2,164 | 2 | 420 | 6,443 |
| Graph changes | 0.00891630 | 2,934 | 2,166 | 3 | 474 | 7,956 |

For the 15 unresolved responses reaching graph search, 244 combinations
of edit and equation were considered. The algorithm excluded 69 duplicate
direct gains, 68 invalid input or equation choices and 12 choices without
a path to the target. It ranked the other 95 and fitted 54. One accepted
graph, v04, reduced its own mean NMSE from 0.00462746 to 0.00437939.
Graph fits consumed 19% of all revision solver calls. This shows an
incremental success at measurable cost. It leaves open whether spending
the same 1,513 calls on a different search would have helped more.

### How the algorithm chooses an equation to revise

Two decisions here have different guarantees. The first is an exact
choice from a finite list. The second ranks new equations using a local
approximation and requires a full fit to accept one.

**Simplification.** Let \(C\) contain the last committed refit and all
admissible equation checkpoints. Let \(b\) minimize the training loss
\(L\) over \(C\). Keep candidates within
\(\max(10^{-4},0.05 L(b))\) of \(L(b)\) that retain the responses,
reversals and feature tests passed by \(b\), together with the earlier
commitments. Choose the lexicographic minimum of

\[
(\text{added states},\ \text{added links},\ \text{added terms},\ \text{operations},\ L).
\]

The feasible list contains \(b\). Two scans suffice once the metrics are
available. For \(K\) checkpoints and \(m\) checks, selection takes
\(O(Km)\) comparisons. This certifies minimal added complexity within
the list and margin. It gives no guarantee about untried equations.

**Response recovery.** If measured differences are still missed, give
priority to a failed rare intervention, then the largest waveform RMSE
in training standard deviations of its output. Stack its waveform residual
and its residual at the observed extreme with the residuals across all
fitting events. Scale
the first two by the corresponding admission tolerances. Call this
vector \(r\). Apply the same linear transformations to each sensitivity
column. For a coefficient or edit with resulting columns \(V\), compute

\[
 G(V)=1-\frac{\min_d\|r-Vd\|_2^2}{\|r\|_2^2}.
\]

For nonzero \(r\), this is the fraction of the local residual energy
explained by the projection onto the columns of \(V\). Ranking individual
coefficients by \((v^\top r)^2/(v^\top v)\) gives the same order. First
try two blocks of existing coefficients, stopping at a qualifying repair.

If needed, enumerate legal differential equations through which the
driver can reach the target. Let \(u\) denote the centered and scaled
driver. For a filtered path set \(\tau\dot z=u-z,\ z(0)=0\). Test additions
\(a u,\ a z,\ a(u-z),\ a u+b z\). Propagate each perturbation through
the coupled system before computing its score. With \(p\) candidate
equations and six starting time scales, this gives at most \(19p\)
small least-squares comparisons before filtering. Keep one time scale
per equation and edit type, then fit at most four alternatives with
continuous parameters. The score ranks possible fits. A low score cannot
rule out a better nonlinear solution. The two-grid checks, initial values,
graph constraints and earlier commitments decide admission. If no repair
passes, return the incumbent and the unresolved response.

See [selection](../scripts/protected_rehearsal/frontier.py),
[ranking](../scripts/protected_rehearsal/nominate.py) and
[acceptance](../scripts/protected_rehearsal/policy.py).

## What transfers?

- Renaming channels **after compilation** preserved all 28 nominations,
  decisions and selected numerical models. Twenty-five variants reproduced
  every attempted slot exactly. Three had small numerical differences in
  rejected trials. The combined rule also preserved all 28 nominations and
  selections under this check. Its 86 response attempts differed in 18
  rejected trials across three variants. The original recommendations
  replayed in reverse event order with identical forecasts. Both archives
  reproduced all 408 event scores after extraction, with zero maximum
  discrepancy for the combined rule. An independent integrator and operation
  evaluator checked 75 distinct stage choices, with maximum difference
  \(1.93\times10^{-7}\) pooled training standard deviations.
- **Reading the supplied prompts from scratch is a different test.** Twelve
  pairs share the same numerical histories by role. Five had materially
  different final NMSE. All five gaps already existed before this revision.
  In four the upstream reader and fitting dispatch differed. For example,
  the anonymous T2-easy target was a regulatory quantity with unspecified
  sign, while the named insulin target was interpreted as nonnegative.
  The [existing dispatch](../scripts/graph_release/release.py) distinguishes
  an unspecified domain from one with a known sign. These inputs convey
  different information. All sampled training insulin forecasts stayed
  positive. The fifth pair, CSTR-hard, also differed in the later pathway
  audit. The named prompt yielded three projected requirements and the
  anonymous prompt none. This audit alone cannot explain a fitting gap.
- The final graphs represented the extracted pathways on 26 variants.
  Two had no projected pathway clauses. The reader supported only a
  structural family on four. Conditional exact interpolation failed in
  nine cases, with recorded lower bounds no greater than \(1.59\times10^{-8}\)
  in the respective native units. Such bounds do not establish a practical
  lack of fit. All probabilistic specification judgments stayed unresolved
  because the public data did not supply the required error assumptions.

## Independent reproduction

The joint comparison originally shared the initial models and equation
shortlists with the primary study. We then independently rebuilt them in
a new directory containing fresh copies of the 28 prompts and 28 training
files. We ran construction first and continued from that new checkpoint
using the [standalone command](../scripts/protected_rehearsal/connected.py)
at commit `264ff419`. This run had no comparison or previous revision inputs.
It made 474 attempts, 7,956 solver calls and 857 checkpoint audits. No
numerical fallback was needed.

After selection the [comparison program](../scripts/protected_rehearsal/replication.py)
checked both model archives, their forecast receipts and all output
samples. The two runs agreed exactly on all 28 numerical constructions,
all 28 revision choices, all 408 event forecasts, and all 28 scores. The
archives have different provenance. The standalone archive digest is
`5622939ca32fdde4875715fd85afe5aeaa54a1fe9150c0402d4cdbaf2417cbf0`.
We resumed with four workers after using seven for the first revision
run. All 1,579 files under the standalone revision directory, excluding
lock files, matched byte for byte. No timed fit or ranking step repeated.
Reproduction verifies implementation consistency on the same observations.
It supplies no additional evidence about performance on unseen events.

## How to reproduce

Run from the repository root in the project Python environment. Choose an
empty output directory to reproduce construction from scratch. Reuse it
unchanged for a checked resume. The public directory can contain just the
prompt and training split in each packet. The original rehearsal physically
isolated these two files per variant.

Use the [standalone procedure](../scripts/protected_rehearsal/connected.py)
to obtain just the combined rule. It constructs the parents, computes a fresh
shortlist and invokes one response solver. The comparison outputs are never
arguments to this command. The portable archive is
`$clean/connected/MODELS.zip`. Its extracted replay, fit receipts,
per-event forecasts and score checks are under the same directory.

```bash
export PYTHONPATH=src:.
export PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
public=artifacts/phase-c-development-final-v2/public
clean=output/standalone-reproduction
python -m scripts.protected_rehearsal.connected \
    --root "$clean" --public "$public" --workers 4
```

Run the following in the same shell to reproduce the primary study and
controls independently. The final read-only comparison runs only after
both outputs have been locked.

```bash
root=output/protected-rehearsal-reproduction
base=(--root "$root" --public "$public" --workers 4)
python -m scripts.protected_rehearsal run "${base[@]}"
python -m scripts.protected_rehearsal rename "${base[@]}"
python -m scripts.protected_rehearsal detached "${base[@]}"
python -m scripts.protected_rehearsal effects --root "$root" --workers 4
python -m scripts.protected_rehearsal.ablation "${base[@]}"
python -m scripts.protected_rehearsal.alignment "${base[@]}"
python -m scripts.protected_rehearsal.continuation "${base[@]}"
python -m scripts.protected_rehearsal.joint "${base[@]}"
python -m scripts.protected_rehearsal.joint_names "${base[@]}"
python -m scripts.protected_rehearsal.joint_export "${base[@]}"
python -m scripts.protected_rehearsal report --root "$root"
python -m scripts.protected_rehearsal.replication \
    "$root/joint_export" "$clean/connected"
```

The output includes an offline `REPORT.html`, tables in `results/` and a
`protected-rehearsal.zip` containing the report, checksums, complete primary
model archive, separate follow-up archive and prediction instructions.
Use the manifest from the corresponding archive. The primary decision digest
is `51402be85dee155ae1caea7885cdb51b0390a5fe6902db461502a3dc75449b60`.
The joint comparison digest
is `f88d5230ea8ccd7354bf3ad7287ce0b4466ae245bf08b45f8085058c3b9a0691`.
