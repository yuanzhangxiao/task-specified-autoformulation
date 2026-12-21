# What should expand a missing term in an ODE?

21 December 2026 · Development experiment on generated equations · [Design](PHASE_C_EQUAL_EXPANSION_PLAN.md) · [Time allowance](PHASE_C_EXPANSION_TIME_CHECK.md) · [Wider comparison](PHASE_C_EXPANSION_BREADTH_CHECK.md)

[What remains before the pipeline freeze](PHASE_C_FREEZE_STATUS.md)

**Use the broad deterministic search as the default for this equation class.**
Keep language-model proposals available as an experimental source of
additional functions. Requiring one request for every revision has no
demonstrated advantage here. Both sources operate within a bounded
mathematical language. A language model proposing a genuinely new
primitive remains a separate question.

This study tests expansion of an existing equation with two supplied
inputs. The simulator draws the missing function after the design is
fixed. The search receives the observations and a common starting equation.
All 28 development recommendations remain unchanged.

## What changed when we matched work?

We fit 72 previously unseen rate laws, ten training trajectories each.
The first evaluation used 24 new schedules per equation. Each prediction
used the true initial value and known inputs, with no later target
observations. All forecasts were finite. Each 20B method made one proposal
request per repetition. We measured three repetitions and averaged their
scores within each equation. The deterministic result is reused on those
same schedules. Lower forecast NMSE is better.

| Source for the new terms | Sets searched | Training mean | Forecast mean | Forecast median |
|---|---:|---:|---:|---:|
| Existing library only | 18,473 | 0.010906 | 0.024457 | 0.001227 |
| Deterministic | 34,107 | 0.007559 | **0.018876** | 0.000406 |
| GPT-OSS-20B | 34,107 | 0.010034 | 0.023802 | 0.001095 |
| Combined | 34,107 | 0.007962 | 0.019879 | 0.000507 |

Each method can add up to three terms to the parent. Each block searches
the original library plus six new terms. The combined method gets one
block from each source and chooses between the two equations using training
data. It cannot mix two terms from different blocks. We also tested the
alternative that can mix them.

| First method minus second | Mean change | Paired 95% interval | First lower / close / higher |
|---|---:|---:|---:|
| Combined − deterministic | +0.001003 | [−0.000406, +0.003359] | 12 / 52 / 8 |
| Combined − 20B | −0.003922 | [−0.011071, +0.000076] | 21 / 46 / 5 |
| 20B − deterministic | +0.004925 | [−0.000120, +0.014133] | 11 / 38 / 23 |

“Close” uses the larger of 0.0001 NMSE and 5% of the smaller error. The
intervals describe uncertainty in the mean difference across equations.
Every interval above includes zero. The data leave room for a meaningful
difference in either direction. There is no equivalence claim.

One law accounted for 99% of the net difference between combined and
deterministic. Removing it leaves mean NMSE of 0.015993 versus 0.015983
on 71 equations. The full comparison retains that law.

## Where did the two sources help?

| Hidden dependence, 24 laws each | Existing library | Deterministic | 20B | Combined |
|---|---:|---:|---:|---:|
| Nonlinear function of a weighted sum | 0.046265 | **0.032232** | 0.047545 | 0.035247 |
| Compositions of transformed arguments | 0.016164 | **0.013274** | 0.013457 | 0.014058 |
| An operation outside the grammar | 0.010943 | 0.011123 | 0.010403 | **0.010332** |

These are explanatory subgroups. The deterministic proposal rule is
particularly well suited to weighted sums. The first comparison suggests
a small benefit from combined proposals on the third group. The wider
experiment below changed that ordering. The evaluator knows the groups.
The algorithm never uses them to choose the method.

**How much does the mix of equations matter?** If the three groups have
weights \(p_1,p_2,p_3\) in table order, the empirical difference between
combined and deterministic is
\[
0.003015\,p_1+0.000784\,p_2-0.000791\,p_3 .
\]
With the first two equally weighted, the combined mean becomes lower
when the outside group exceeds about 71%. In the wider experiment
deterministic had the lowest mean in every group. Varying the proportions
there cannot change its lead on these point estimates.

This also gives a simple sensitivity bound. Let \(r_{mg}\) be the measured
mean for method \(m\) on group \(g\), with \(R_m(p)=\sum_g p_g r_{mg}\).
For a fixed method its largest excess mean error over the best *fixed*
method at the same mixture is
\[
\max_{p\in\Delta}\{R_m(p)-\min_n R_n(p)\}
=\max_g\{r_{mg}-\min_n r_{ng}\}.
\]
For each competitor the difference is linear in the weights and takes
its maximum at a single group. Taking the maximum over competitors gives
the identity. Among the three primary choices the worst excesses are
0.000791 deterministic, 0.003015 combined and 0.015314 for 20B.
This bound treats group means as fixed. It provides no guarantee for
new equations within a group or a fourth group. The report lets readers
vary the weights without rerunning the fits.

The simulator used \(X=s\tanh(u)\), \(Y=s\tanh(v)\) for \(s=1\) or 3,
with a shared multiplier \(g\) chosen separately for each law to give the
missing term RMS 0.5 on independent probes. The hidden equation was

\[
\dot y=0.12+0.35u-0.31v-0.45y+g\{H(X,Y)-H(0,0)\}.
\]

The explorer numbers equations starting at 1. The tables use zero-based
IDs. The two examples below deliberately show large differences. The
means above include every equation and every draw.

**Equation 24, `case-023`, seed 105.** Here \(s=3\) and
\(H(X,Y)=\sin(X-2Y)\). The residual diagnostic suggested the direction
\((0.364,-1)\). Both generators proposed a sine of \(X-3Y\). After
deduplication, the combined search placed this sine in the 20B block
and a corresponding tanh in the deterministic block. The deterministic
search could use both at scale 1. The combined search lost that pair.
The per-draw forecast NMSE was **0.43874**. Allowing the two blocks to
mix terms restored the deterministic forecast at **0.22430**. This
was still a difficult equation.

**Equation 68, `case-067`, seed 111.** Here \(s=3\) and

\[
H(X,Y)=\{1+[\tanh(X)+\tanh(Y)]^2\}^{-0.99725\ldots}.
\]

The noninteger power is outside the allowed grammar. The proposed
\(\tanh(XY)\) and \(\exp[-(X+Y)^2]\), together with an existing
product term, yielded an approximation with NMSE **0.00258** versus
**0.01531** for the deterministic method. One proposed function also
appears in the deterministic list. The particular combination mattered.
Averaged across the three draws, combined achieved **0.00897** here.

**Recovery is a separate metric.** On 1,024 new input pairs a single
deterministically proposed term matched the centered hidden effect up to a
multiplier for 3 of 72 laws. No 20B response offered a single such term
in 216 calls. Several terms can together reproduce a function. When
we checked the entire fitted rate against the simulator, the relative
error was at most 5% of the missing effect's norm in 126, 103 and 125
of the 216 paired deterministic, 20B and combined trials respectively.
The deterministic count repeats the same 42 of 72 laws three times.

## Checks on budget and search design

1. **Pool the twelve new terms.** At exactly 36,051 sets per method,
   deterministic, 20B and combined averaged 0.016989, 0.023100 and
   0.018675. Pooling gave the combined search an improvement of 0.001204.
   The deterministic search also benefited. With no reserve to fill in
   missing terms, the original two-block scores were 0.019192, 0.023919
   and 0.019977. Choosing between two full searches, at additional cost,
   achieved 0.018193.
2. **Price the request.** Equal fitting counts give the LLM methods an
   extra request. When the same allowance is worth 2, 6 or 30 more
   six-term blocks, deterministic search averages 0.018451, 0.015808
   or 0.011480 respectively. A separate timing check allowed one CPU
   thread the measured service time of each request. It completed an
   average of 121.15 total blocks (965,488 distinct subsets), spent
   6.30 of 6.80 seconds and reached the 194-block cap 29 times.
   Its NMSE was **0.011701**, a paired change
   of −0.008178 from combined (95% interval [−0.014119, −0.003233]).
   These are elapsed-time allowances. GPU and CPU prices, power and
   throughput differ. The check excludes job setup and queueing.
3. **Check the common start of each schedule.** The first input knot
   follows one of four ramps. An additional audit compared the complete
   input history up to each sample with the training histories. All 1,728
   schedules shared their first eight post-start samples with a training
   event. Using only the remaining 56 samples gives mean NMSE 0.021113,
   0.026614 and 0.022254 for deterministic, 20B and combined. The
   trajectories still start at time zero and run without a restart.

### Equal work after a wider common search

This [exploratory check](PHASE_C_EXPANSION_BREADTH_CHECK.md) retained
the original 72 laws and responses and used **1,728 further schedules**.
Every method starts with 30 identical blocks of deterministic compositions.
Two final blocks vary by proposal source. The reference continues through
the next twelve reserve terms. Compare within this table because the
schedules differ from the first table.

| Last two blocks | Sets searched | Forecast mean | Chose a final block / 216 | Used a 20B term / 216 |
|---|---:|---:|---:|---:|
| Further reserve | 268,617 | 0.015112 | 0 | 0 |
| Deterministic | 268,617 | **0.011212** | 93 | 0 |
| 20B | 268,617 | 0.014860 | 35 | 35 |
| Combined | 268,617 | 0.012133 | 100 | 17 |

Combined was better on four laws, close on 64 and worse on four.
Its mean change from deterministic was +0.000920 (95% interval
[−0.0000045, +0.002600]). The 20B change from deterministic was
+0.003648 (95% interval [+0.000576, +0.009300]). On the 24
outside-grammar laws, the means were 0.003912 deterministic, 0.004426
20B and 0.004183 combined. Giving the deterministic search 30 more
blocks in exchange for the request gave 0.011572 across all 72. Extra
search can improve training error while degrading a new forecast.

### Integrity checks

Nine ACES jobs completed. The 216 physical requests used 602,722 tokens.
The job elapsed times sum to 2,722 GPU allocation seconds including startup.
Each 20B and combined trial shared the same cached response and was charged
for a full request when compared as a standalone policy.
The parser accepted at least one expression in 210 replies and 622 of
648 available slots. Every failed slot and every failed request remained
in the comparison. In the primary experiment, 94 of 216 selected 20B
equations and 40 of 216 combined equations used a term from the response.
An independent quadrature calculation changed forecast NMSE by at most
\(1.47\times10^{-8}\) for the main methods and controls and
\(4.12\times10^{-9}\) in the wider experiment.

### Which part of the algorithm depends on the input order?

The allocation cycles through eligible assignments. A truncated list can
end halfway through the choices for a family. Simply reversing the input
dictionary, holding the declared inputs, clues and response strings fixed,
changed forecast NMSE by over 1e−10 on **36 of 648** paired decisions.
Nine were deterministic, 16 were 20B, and 11 were combined. The resulting
mean NMSEs were 0.019241, 0.023806 and 0.019932 respectively. This was a
stress check after evaluation. We never chose an order by its score.

The [binding adapter](../scripts/equal_expansion/binding_order.py)
constructs the list from the ordered external inputs of the contract.
This reproduced the original terms, coefficients and training losses on
all 648 decisions, even with the dictionary reversed. The registered
packets already had that order. The check addresses serialization of
the slot dictionary. An actual change in declared role order, a new
response to renamed variables or a different interpretation of the
task remains a separate question.

## What the comparison measures

The public statement is “A signed output responds to two prescribed signals.”
For this subproblem we also supply the same affine parent and known decay.
The expansion rule sees the fitted parent, the generic roles of its
arguments and ten training events. The hidden effect stays with simulation
and assessment. The equations are new to this experiment. There is no claim
about the model's pretraining corpus.

At a single revision step the algorithm does the following.

1. Refit the intercept and input gains. For each candidate pair of varying
   inputs, propagate small rate changes through the parent. Project away
   the changes that refitting known gains can already produce. Use the same
   local polynomial diagnostic as in the [previous study](PHASE_C_COMPACT_DEPENDENCIES.md).
2. The deterministic rule projects the arguments onto a direction with
   small integer weights and tries sine, tanh and a Gaussian. If the
   projection is unsupported it tries the same individual functions.
   GPT-OSS-20B gets the same evidence about
   directions and symmetries, plus the current library. It may supply
   three functions in the restricted grammar. The runtime alone binds
   arguments, checks ranges and assigns gains.
3. Form two blocks of six distinct new terms per method. Cycle through
   families and try distinct input assignments before repeated ones. Skip
   zero and proportional terms on probes. Fill shortages with the same
   sequence of simple compositions. Give each method the same 48 common
   terms. The combined method takes six terms from the 20B stream and six
   from the deterministic stream, skipping collisions.
4. For each block find the best training rollout using at most three terms.
   Compare those two fits on training data. Keep the first within
   \(10^{-10}\), which favors 20B for the combined method. Verify the
   chosen models by direct integration. Seal the decisions before scoring.

No step uses the equation index, population label, simulator formula,
benchmark name or a manually chosen signal to favor one source. We also
tested variable renaming and a three-input binding problem with a different
decay. In the latter, we supplied a family containing the correct term.
That test checks input assignment and fitting only.

### Why these budgets can be matched exactly

For prescribed inputs, a fixed decay and a sum of terms with free gains,
the numerical forecast is linear in the fitted coefficients, even when the
input functions themselves are nonlinear. The runtime integrates each
basis response and uses a least-squares solve for each allowed subset.
To see why this works, let \(D_S\) contain the integrated responses to the
mandatory terms and the proposed subset \(S\). Subtract the response to
the known start from each observation and stack the results as \(b\).
The lowest squared loss for this subset is
\(\|(I-D_SD_S^+)b\|^2\), with \(+\) denoting the pseudoinverse.
Checking every allowed subset therefore gives a global training minimum
inside the finite search blocks, up to numerical rank and tie tolerances.
It cannot guarantee a correct
family, a good forecast or optimality with nonlinear state feedback.

Let \(C(p)=\sum_{j=0}^3 {p\choose j}\). The two blocks overlap exactly in
their 48 common terms. There are \(C(48)=18{,}473\) shared subsets and
\(C(54)-C(48)=7{,}817\) additional subsets per block. The total is 34,107
per method per draw. This counts distinct term sets. We reuse shared
work across policies. Large searches run in chunks that can recompute
common subsets, so the count measures coverage. Some different term
sets can span the same function space. At fixed block width and fixed term
cap three, the number of extra supports is quadratic in the common library
size per additional block. The full common search is cubic.

Every method uses all training events for its final fits. The local
polynomial score in the direction diagnostic omits each training event
in turn with the original fitted parent held fixed. The forecast metric
averages squared errors after the initial sample, divided by training output
variance. First average over 24 independent schedules, then over the three
draws, then over 72 equations. The paired bootstrap resamples whole laws
within the three populations. Each repetition estimates the use of one
call. No method gets to pick a favorable seed.

### Reproduction

The registered comparison is [the prospective plan](PHASE_C_EQUAL_EXPANSION_PLAN.md)
in `81d21937`. The generator and study interface were committed in
`edbe1ddc`. Use a checkout containing `4329c2e5` for all the analyses.
The [additional measured-time control](PHASE_C_EXPANSION_TIME_CHECK.md)
was defined after inspecting the service times for the first 48 requests,
before scoring any new schedules.

~~~bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1
p=output/20b-equal-budget-20261221
python -m scripts.equal_expansion.study "$p/prompts"
python -m scripts.equal_expansion.select "$p" baseline --workers 3
python -m scripts.equal_expansion.timing "$p" profile --workers 3
~~~

On a new run, the three repetitions have three request batches each.
Run the existing ACES launcher with each batch directory as its argument.
Only the immutable synthetic prompt manifest and checked transport files
leave the machine. With the archived responses no GPU work is needed.

~~~bash
# Only for new requests, then check job completion before fetching.
for b in "$p"/prompts/rep-*-batch-*; do
    python -m scripts.interaction_evidence.aces submit "$b"
done
# After completion, for any batches that have no local responses yet.
for b in "$p"/prompts/rep-*-batch-*; do
    python -m scripts.interaction_evidence.aces fetch "$b"
done
~~~

With the verified receipts in place, run the remaining commands in order.

~~~bash
python -m scripts.equal_expansion.select "$p" paired --workers 3
python -m scripts.equal_expansion.timing "$p" freeze
python -m scripts.equal_expansion.assess "$p" --workers 3
python -m scripts.equal_expansion.verify "$p"
# Optional wider sensitivity analysis, reusing the same replies.
python -m scripts.equal_expansion.breadth "$p" --workers 3
python -m scripts.equal_expansion.breadth_check "$p" --workers 3
# Optional assignment-order sensitivity analysis.
python -m scripts.equal_expansion.binding_order "$p" --workers 3
python -m scripts.equal_expansion.binding_check "$p"
python -m scripts.equal_expansion.report "$p"
(cd "$p/report" && shasum -a 256 -c SHA256SUMS)
~~~

The local archive `equal-expansion.zip` includes the report, data tables,
selected equations, curves for the primary schedule set, supplementary
scores, the three plans and a checksum manifest. It contains no raw provider
logs. Replaying the experimental workflow requires the separate working
checkpoints and the project environment.

The local report is `output/20b-equal-budget-20261221/report/REPORT.html`.
The archive rebuilt identically. Its SHA-256 is
`9d37503808efab5d032c73c96c1a20c6a97d65da00c6e2ce0e4d2319b4fd46d4`.
Recomputing the 25,920 primary and reference event errors directly from
the archived curves agreed within 1e−12 NMSE. The tables reproduced
every mean and median for the primary and wider evaluations.

Use the recorded time ledger for exact replay. A fresh machine will
measure different times. A new GPU run can also return different proposals
with the same random seeds. The generator, scoring, selection and checked
receipts are separately bound to their inputs. No released benchmark data,
prompts or production models changed.
