# What does an open mathematical proposal add?

**Study of 72 synthetic equations · 21 December 2026**

Keep the deterministic search as the starting point. Give the language
model freedom to suggest new analytical families. Let the algorithm try
different arguments to the suggested functions, fit their coefficients
and check their domains. The last part is promising in a replay. This
experiment gives little evidence for paying for a 20B call on every
equation.

## Why change the grammar?

The previous experiment asked for a narrow vocabulary so that every
accepted suggestion could be translated to the existing solver, bounded
on its input region and fitted at predictable cost. It allowed just four
named functions, a few integer constants, squares and cubes. This was an
implementation choice. It prevented a fair test of expansion outside
that language.

I checked the 24 previously excluded cases. Of 72 requests, 71 returned
complete packets with 213 expressions. The previous reader accepted 207.
The new reader understands 209, and none of those uses the missing
operators. The old instructions themselves constrained what was proposed.

The new experiment lets 20B suggest **any real analytical expression**
in three text fields. The numerical reader accepts arithmetic, real
powers, decimal constants, three free inner coefficients, 40 unary
functions, three named binary functions and a local function defined
by an expression. It checks a bounded mathematical expression tree and
never runs generated code. It records unknown operations explicitly.
A proposal can therefore go beyond what is executable today. The reader
does not claim to implement every analytic function. These changes apply
to the experiment. The production parser and previous results are intact.

## The primary comparison

Each row uses 24 equations. Every search starts with 48 fixed terms.
The only change is how it spends six additional family fits.

* **Deterministic** uses six families in a fixed order. The first three
  are sine, tanh and a Gaussian applied to a fitted weighted sum.
* **20B** uses three proposed expressions in both argument orders.
* **Combined** uses those first three deterministic families and the three
  proposals with their original argument order.

Average forecast NMSE is lower when predictions are better. All three
methods had the same training information and maximum fitting work.

| Hidden term | Deterministic | 20B | Combined | Combined better / near tie / worse vs deterministic |
|---|---:|---:|---:|---:|
| Known family with unknown weights | 5.21e−27 | 0.023945 | 5.21e−27 | 0 / 24 / 0 |
| New composition of familiar operations | 0.008572 | 0.025908 | 0.007158 | 3 / 20 / 1 |
| New operation | 0.000438 | 0.011287 | 0.000405 | 2 / 22 / 0 |
| All 72 | 0.003003 | 0.020380 | 0.002521 | 5 / 66 / 1 |

The table preserves the original numerical outputs. **One of 216
20B selections has a pole between observations**. Applying the subsequent
training check changes its group mean to 0.011267 and the overall 20B
mean to 0.020373. It leaves the deterministic and combined methods
unchanged. Use the checked values for a comparison of admissible models.

The combined method lowered the mean by 0.000483. The paired 95% bootstrap
interval for combined minus deterministic was [−0.001214, +0.000008].
The median across equations was 0.00001043 vs 0.00001063. The starting
library alone scored 0.022435 on average.

**Two equations account for 97% of the net reduction.** Both contain
\(\sin(a\tanh(XY)+bY)\). In the interactive report, equation 20 improves
from 0.06485 to 0.04563 and equation 56 from 0.02945 to 0.01509. In
equation 20 the first draw reaches 0.00719 by using a proposed combination
of \(XY\), \(XY^3\) and \(Y\exp(-X^2)\). The other two combined draws
score 0.06485. This is a useful approximation with familiar operations.
Masking every new operator in the original combined replies leaves all
72 equations practically tied with the unmasked results.

## Does the result hold if we charge for inference?

Each method could spend up to 160 profile evaluations in each of six
slots and check every subset of at most three optional terms, up to 26,290
subsets. Invalid or duplicate suggestions consume slots. Unused work
is not padded. The deterministic search often finished earlier.

For a second comparison we used the measured service time of one 20B
call plus the largest one-block CPU time among the three policies on the
same equation and draw. The deterministic search can then complete more
six-family blocks in its original order. One service second buys one
single-thread CPU second under this convention. It is a comparison of
latency budgets. The machines differ in price, energy use and throughput.

| Common time allowance | Deterministic, more blocks | 20B | Combined | All unary functions, separate control |
|---|---:|---:|---:|---:|
| Unknown weights | 5.21e−27 | 0.023945 | 5.21e−27 | 5.21e−27 |
| New composition | 0.006275 | 0.025908 | 0.007158 | 0.009105 |
| New operation | 0.000441 | 0.011287 | 0.000405 | 0.0000433 |
| All 72 | 0.002239 | 0.020380 | 0.002521 | 0.003049 |

Against that longer deterministic search the combined method had
6 practical wins, 57 near ties and 9 losses. The mean difference was
+0.000282 with interval [−0.000674, +0.001483]. Neither comparison
establishes a reliable overall advantage for the combined method.
Completing all 25 deterministic blocks would score 0.000574 overall.
Only 50 of the 216 time allowances permitted all 25 blocks.

The separate unary control retains the first deterministic block and
then tries each registered unary function in alphabetical order on
\(AX+BY\), subject to the same time allowance. The method sees neither
the type of problem nor its hidden operator. It changes which equations
are representable.

| Eight equations of each type | Six deterministic slots | Combined | All unary functions | Numerically recovered by unary search |
|---|---:|---:|---:|---:|
| \(\arctan(z)\) | 0.00000608 | 0.00000608 | 2.83e−26 | 8 / 8 |
| \(\operatorname{asinh}(z)\) | 0.00001138 | 0.00001092 | 4.47e−26 | 8 / 8 |
| \((1+z^2)^{-p}\) | 0.001297 | 0.001197 | 0.000130 | 0 / 8 |

Here \(z=aX+bY\). The last family needs a composition and an exponent.
Increasing the list of unary names alone leaves that gap.

## What was recovered?

We compared the fitted right-hand side with the generating rate on
1,024 fresh input pairs, using a relative error tolerance of \(10^{-5}\)
normalized by the missing term. This measures numerical agreement.
Symbolic identity would require a separate argument.

* Deterministic and combined each recovered the 24 known-family equations
  on every draw. Neither recovered an equation in the other two categories.
  The original 20B expansion recovered none across all three categories.
* Even without the exact operator, the primary deterministic and combined
  methods approximated 16 of the 24 new-operation equations to within
  1% relative rate error on every draw. A small forecast error does not
  identify the functional form.
* The evaluator gave the fitter each correct family with the coefficients
  withheld, using the same single-family fitting cap. It recovered **72/72**
  with maximum relative error \(1.62\times10^{-11}\) or less. This
  separates a proposal problem from a general inability to fit the right
  family on these data. It does not guarantee success for every equivalent
  parameterization.

## How much did the language model contribute?

There were 216 complete primary responses. Of 648 formula strings,
631 could be fitted and only 20 used an operation outside the old
vocabulary. Recovering eight alternate mathematical definitions changed
no forecast. Interpreting another eight undeclared capitals as free
parameters gave no practical advantage. No complete primary suggestion
in the new-operation group used arctangent or inverse hyperbolic sine.

We separately paired each equation's third draw with one fresh call
using the same seed and evidence. We explicitly requested at least one
operation beyond the previous vocabulary without listing any of the hidden
ones. The number of replies meeting that request rose from 8 to 71 out
of 72. Mean 20B NMSE increased from 0.01944 to 0.02263. Combined NMSE
moved from 0.002903 to 0.002896, with 71 practical ties and one loss.
Neither prompt was selected on these outcomes.

### Exploratory replay with the same six slots

Retain each suggestion and use its exchange slot for \(h(AX+BY)\)
if it contains a unary operation \(h\). The fitter chooses both weights.
This replay followed inspection of the results. It is a hypothesis for
independent replication.

| Open prompt | 20B with exchanged arguments, screened | 20B with fitted arguments | Numerically recovered draws |
|---|---:|---:|---:|
| Unknown weights | 0.023945 | 0.014650 | 25 / 72 |
| New composition | 0.025908 | 0.021528 | 0 / 72 |
| New operation | 0.011267 | 0.010604 | 0 / 72 |
| All | 0.020373 | 0.015594 | 25 / 216 |

On the matched novelty request the same rule lowered mean NMSE from
0.022628 to 0.016270. It recovered two arctangent equations from
suggestions using the wrong argument. In **equation 57**, 20B proposed
\(A XY+B\arctan(XY)\). Simultaneously reversing both inputs leaves that
term unchanged. The hidden term changes sign. The algorithm extracted
arctangent, fitted \(\arctan(2.25604X+2.77996Y)\) and lowered NMSE
from 0.002827 to \(2.85\times10^{-27}\). Equation 60 is the other case.

Naming useful operations and identifying when to use them are distinct.
For the 16 directly representable new-operation equations in that prompt
control, the right name was available twice. Randomly reassigning the
same 72 packets would supply it 2.22 times in expectation. This comparison
counts availability only. It gives little evidence that 20B recognized
which cases needed those operations.

**Decision.** Retain open proposals as an optional source of families.
Keep deterministic candidates available. The next prospective test should
compare proposals matched to the training evidence with shuffled proposals
and deterministic search on fresh systems, including hidden functions of
more than one argument that cannot reduce to a single weighted sum.

## Audit and scope

The controlled task was to extend the rate of one scalar ODE. With
\(X=\tanh u\) and \(Y=\tanh v\), the evaluator generated

\[
\dot y=0.12+0.35u-0.31v-0.45y+
g[H(X,Y)-H(0,0)].
\]

The search knew the decay and the input coordinates. It estimated the
intercept, input gains, optional terms and their parameters. The same
algorithm, training summary and prompt ran on every case. Only the
simulator and final analysis saw the generating form and category. We
designed the first group to lie in the deterministic library. Several
other groups also favor a weighted-sum argument. This experiment speaks
to expansion of one known equation under noise-free observation. It
does not establish generality across arbitrary ODEs, discovery of a
latent graph or performance on the benchmark test splits. Those splits
remained closed.

* Each equation had ten training schedules and 24 new forecast schedules.
  Forecasts use the supplied initial value, future input paths and no
  later observed target values. NMSE divides mean squared error after
  the initial time by training output variance. Average three separate
  single-call decisions within each law, then weight laws equally.
  There is no best-of-three selection.
* A practical tie allows the larger of 0.0001 NMSE and 5% of the smaller
  loss. Intervals use 10,000 paired resamples of the 24 matched blocks,
  retaining each block's three equations, schedules and draws. These
  descriptive intervals refer to this simulation design. Subgroups are
  small, with no adjustment for multiple comparisons.
* The primary plan was committed at 82f6479d. A training arithmetic check
  detected cancellation before any new reply was inspected. At ac88eeb3
  we centered profiled columns, retained their offsets in rollouts and
  restarted all training fits. The free intercept preserves the equation
  family. The nine request manifests were byte-identical. The same ACES
  responses were used once.
* ACES ran nine primary H100 jobs and three extra prompt-control jobs.
  Primary service used 481,107 tokens in 811.60 seconds, averaging 3.76 s
  per call. The additional 72 calls used 182,331 tokens in 337.49 seconds.
  Total allocation durations including startup were 2,151 and 813 GPU
  seconds respectively. Shared packets were charged in full to each
  standalone 20B policy. Single-thread CPU charges averaged 0.158, 0.248
  and 0.224 s for the fixed deterministic, 20B and combined fits.
  A separate replay measured shared training preparation at 0.0241 s
  per equation and the common design at 0.0020 s. The mean opportunity
  allowance was 4.015 s, permitting 19.17 deterministic blocks.
* In equation 39, draw 1, the nominal 20B expression contained a nonzero
  multiple of \(XY/[1-0.862953(X^2+Y^2)]\). The denominator changed sign
  twice in every training event. Doubling quadrature order moved the
  apparent score from 0.00349 to 0.01614. Neither is a valid continuous
  forecast. A separate training replay checked explicit divisors and the
  cosine denominator in tangent. It flagged 44 fitted slots including
  repeats and altered one primary selection and its duplicate masked
  control. The replacement scored 0.002034. The guard uses no extra
  suggestion or fit slot. It cannot certify all singularities.
* Independent RK4 integration on the 648 screened primary decisions
  differed from the reported NMSE by at most \(1.28\times10^{-9}\).
  The novelty prompt also produced two nonsmooth cases. Refining RK4
  to 1,024 substeps gave absolute score differences of 0.00000163
  and 0.00000454 for equations 46 and 71. The original comparison
  remains unchanged at the stated precision.

The report numbers equations, schedules and draws from 1. The archive
starts at 0. For example, equation 57 is case-056. The original ledger
digest begins ca8d2d7620ec. The argument and denominator checks have
separate ledgers. The accompanying plan, arithmetic note and individual
control notes specify the full design.

### Archive identifiers

~~~text
Forecasts    ca8d2d7620ec366897b7856b5099d41f19b0a3687475d92a101efbd039800345
Divisors     65e1a7b033c2c23d971e5a5db53bbc1462a516269062a32d6302862b34ec89c8
Arguments    6f42a202945ab55e49f45bdd4e72a6f63fa3a7b1e0cd43671bfe59db763637ff
~~~

### Reproduce the report from the cached study

Run from the project root in the study's Python environment. The original
receipts and decisions stay in the experiment directory. These commands
do not submit jobs or call a language model.

~~~bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
H=output/20b-open-expansion-20261221
R="$H/centered"
python -m scripts.open_expansion.experiment verify "$R"
python -m scripts.open_expansion.domain "$R"
python -m scripts.open_expansion.arguments "$R"
python -m scripts.open_expansion.report "$R" "$H/report" --include-study-note
python -m scripts.open_expansion.verify "$H/report/open-expansion.zip"
~~~

The last command also works on a standalone copy of the archive in the
project environment. It verifies the checksums, reconstructs scores from
the saved curves and integrates each distinct fitted model independently.
In the output, the raw maximum includes the original singular decision.
The screened primary maximum uses its training-selected replacement.
