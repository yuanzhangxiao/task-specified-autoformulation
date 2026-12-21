# Was the generating equation in the deterministic family?

21 December 2026 · Post-hoc audit of the two equal-budget comparisons on 72 synthetic equations

**The complete deterministic library could express 29 of 72 equations.
The smaller search actually offered an exact representation for 3. The wider
search offered one for 4.** All of these were recovered to numerical
precision. One equation missed by both searches explains most of the
average advantage over GPT-OSS-20B.

We retained every draw, every original training decision and every forecast.
Only the evaluator could inspect the generating functions. We made no new
inference requests or fits. No development benchmark, public prompt,
production rule or held-out benchmark result entered this audit.

## 1. The two groups

The deterministic library includes the starting terms, every possible
direction returned by the deterministic proposal rule, and its entire
reserve of compositions. We let **any three** of the 2,492 distinct bound
terms combine for this membership question. This relaxes the search
budget and block restrictions. The actual search never received such a
large joint fit. The columns in the table are the **original mean forecast
NMSE** for each method. Lower is better.

| Budget | Exact rate in full deterministic library? | Equations | Deterministic | GPT-OSS-20B | Combined |
|---|---|---:|---:|---:|---:|
| Smaller | Yes | 29 | **0.037059** | 0.048847 | 0.040217 |
| Smaller | No | 43 | 0.006614 | 0.006911 | **0.006163** |
| Wider | Yes | 29 | **0.024460** | 0.032522 | 0.026536 |
| Wider | No | 43 | **0.002278** | 0.002949 | 0.002419 |

Each equation got ten training events and 24 fresh schedules per
comparison, with scores averaged over the three proposal repetitions
before taking the mean over equations. The two methods that use 20B
shared a reply per repetition and reused it for the wider search. The
deterministic fit repeats identically within a budget. There were 216
physical requests. The two comparisons share all 72 equations.

### What actually reached the fitter?

For each law we recovered the exact set of inputs, scales and blocks from
its saved deterministic fit. We assigned that same label to all three
methods. The original algorithm searched the 48 common columns plus one
six-column block at a time and could choose at most three terms. The
smaller search used two blocks (34,107 distinct subsets). The wider search
used 30 additional shared blocks before the two competing blocks (268,617
subsets). These are matched fitting counts. Each language-model method
also used an inference call.

| Budget | Exact rate among the deterministic subsets actually evaluated? | Equations | Deterministic | GPT-OSS-20B | Combined |
|---|---|---:|---:|---:|---:|
| Smaller | Yes | 3 | 1.04 × 10⁻¹⁶ | 0.009025 | 0.000423 |
| Smaller | No | 69 | 0.019697 | 0.024444 | 0.020725 |
| Wider | Yes | 4 | 9.46 × 10⁻¹⁷ | 0.004398 | 0.000448 |
| Wider | No | 68 | 0.011872 | 0.015476 | 0.012820 |

There is an intermediate question. Keeping the same budget and grouping
rules, could **any** possible direction estimate have delivered the
exact equation? We enumerated the direction grid and fallback before
reading the fitted scores.

| Budget | Reachable within this budget? | Equations | Deterministic | GPT-OSS-20B | Combined |
|---|---|---:|---:|---:|---:|
| Smaller | Yes | 5 | 0.154027 | 0.222274 | 0.168577 |
| Smaller | No | 67 | 0.008790 | 0.008990 | 0.008782 |
| Wider | Yes | 6 | 0.099730 | 0.135068 | 0.109366 |
| Wider | No | 66 | 0.003165 | 0.003932 | 0.003294 |

In the smaller experiment equations 14, 19 and 22 reached the deterministic
fitter. Equations 20 and 24 were reachable but missed. The wider search
also supplied equation 48 to all three methods in the shared prefix. All
other covered equations would have required a different allocation of
terms or permission to mix blocks. Numbers start at 1 in the report.
Equation 24 corresponds to case-023 in the experiment files.

None of these 72 laws was exactly representable by the original 48
columns alone. The interval calculation found blocks for which even the
48 columns **plus** six more could express none of the laws.

## 2. What drove the result?

For each equation take 20B error minus deterministic error. Summing over
the 29 covered equations gives **96.4% and 89.0%** of the net differences
at the smaller and wider budgets. The equations whose exact forms actually
entered the fitter account for **7.6% and 6.7%**. These are signed shares
of a net change. They do not measure a causal effect of library membership.

* **Equation 24** alone contributes **88.6% and 74.0%**. The hidden
  term is \(\sin(X-2Y)\) at scale 3. The deterministic direction estimate
  led to \(\sin(X-3Y)\). Neither roster contained the correct term. In the
  smaller search the algorithm could combine a sine and a tanh of the
  approximate direction. Its NMSE was 0.224299 versus 0.538459 for 20B
  and 0.295778 for combined. Removing this law leaves smaller-search means
  of 0.015983, 0.016553 and 0.015993. All summary tables retain it.
* **Equation 20** is \(\sin(3X+2Y)\) at scale 3. All three methods missed
  the direction and had the same high error (0.545838 and 0.414921).
  Equations 20 and 24 help explain the high mean error inside the library.
  The two coverage groups have different difficulty and composition.
* **Equation 27** illustrates why matching strings undercounts coverage.
  The law is \((e^{-X^2}-\sin Y)^2\). The full catalogue supplies both
  squared terms and the product. Coefficients \(1,-2,1\) give an exact
  identity after centering. Across the panel there are 23 single-term
  witnesses and six three-term witnesses.

### Where could the LLM have supplied a missing function?

Of the 43 unavailable equations, 19 have a literal expression in the
permitted 20B grammar. All 57 replies for these equations fell short of
exact recovery. This remains true when allowing **every legal argument
and scale assignment** of each reply's valid suggestions together with
the 48 shared columns, even before the original truncation. The 24
remaining laws use arctangent, inverse hyperbolic sine or a noninteger
power, which the interface would not accept literally. This is a syntax
statement about the generating expression.

| Budget | Can 20B write the omitted expression? | Equations | Deterministic | GPT-OSS-20B | Combined |
|---|---|---:|---:|---:|---:|
| Smaller | Yes | 19 | 0.000917 | 0.002500 | 0.000897 |
| Smaller | No | 24 | 0.011123 | 0.010403 | 0.010332 |
| Wider | Yes | 19 | 0.000214 | 0.001083 | 0.000191 |
| Wider | No | 24 | 0.003912 | 0.004426 | 0.004183 |

On the 19, combined beat deterministic by the practical margin on one
equation and was close on 18 at both budgets. For equation 11 the missing
shape was \(\exp[-((2X+Y)/2)^2]\). In one draw the combined model used
\(A\,\mathrm{sigmoid}(A+B)\), with \(A=3\tanh u,\ B=3\tanh v\).
This term extends the library. For equation 68, the 20B suggestions
\(\tanh(XY)\) and \(\exp[-(X+Y)^2]\) behind a strong improvement were
**both** already in the deterministic reserve. Early availability can
matter as much as a new operation.

Across the two budgets, the selected 20B terms have 79 distinct
expression, scale and argument records. They reduce to 72 distinct
functions up to equivalence and fitted outer gain. We found single-term
deterministic representations for 41, two-term representations for 9,
and exclusions for 22. These are counts of terms. Among 129 combined
fits on the 43 outside laws, 7 used a new term at the smaller budget
and 3 at the wider one. This association cannot isolate the effect of
any single term.

### What if the inner weights count as parameters of the same family?

This is a useful alternative definition. The original fitter estimated an
outer gain. It could not change 3 to 2 inside a sine. If we also group
all laws of the form \(h(aX+bY)\) with the covered equations, where
\(h\) is sine, tanh, sigmoid or Gaussian and the weights can vary,
18 more equations join the covered group. A centered sigmoid is also a
rescaled tanh with half the argument. This is a descriptive grouping.
No inner weights were refitted, and we make no exclusion claim for an
unrestricted continuous family.

| Budget | Full library or matching weighted-sum template? | Equations | Deterministic | GPT-OSS-20B | Combined |
|---|---|---:|---:|---:|---:|
| Smaller | Yes | 47 | 0.022939 | 0.030771 | 0.024879 |
| Smaller | No | 25 | 0.011238 | 0.010699 | 0.010479 |
| Wider | Yes | 47 | 0.015177 | 0.020502 | 0.016449 |
| Wider | No | 25 | 0.003759 | 0.004253 | 0.004019 |

Only one law in the latter 25 had a literal expression the 20B interface
accepted, equation 39, \((X^2Y)^2\). The experiment provides little
evidence on discovery of unfamiliar compositions that are available to
the language model alone. A follow-up should sample many such laws
separately from changes in numerical weights and include an explicit
continuous inner-weight search under matched computation.

## 3. Robustness and statistical interpretation

### Approximate recovery of the right-hand side

For each fitted equation we computed the original rate error on 1,024
independent pairs of inputs from the uniform distribution on \([-1,1]^2\).
We divided the Euclidean norm of the full rate error, including the
refitted intercept and input gains, by the norm of the hidden contribution
\(g[H(X,Y)-H(0,0)]\) on those pairs. The shared decay cancels. This
gives a direct measure of approximation even when exact coverage fails.

| Budget | In full library? | Fits within 5% for deterministic | For 20B | For combined |
|---|---|---:|---:|---:|
| Smaller | Yes | 42/87 | 29/87 | 40/87 |
| Smaller | No | 84/129 | 74/129 | 85/129 |
| Wider | Yes | 45/87 | 33/87 | 42/87 |
| Wider | No | 90/129 | 83/129 | 91/129 |

The deterministic counts represent three copies of the same solution per
law. On the outside group it closely approximated 28 of 43 distinct laws
at the smaller budget and 30 at the wider budget. These thresholds assess
accuracy on a particular distribution of input values. They cannot
establish symbolic equivalence or performance on extrapolation.

### Forecast differences

Alternative minus deterministic forecast NMSE on the 43 outside laws.
The practical threshold is the larger of 0.0001 and 5% of the smaller
error in each pair. Intervals use 10,000 paired bootstrap draws of whole
equations within the original generator groups. Treat them as descriptive
given the post-hoc split, small groups and multiple comparisons.

| Budget | Alternative | Mean change | 95% interval | Lower / close / higher |
|---|---|---:|---:|---:|
| Smaller | 20B | +0.000297 | [−0.000455, +0.001206] | 5 / 29 / 9 |
| Smaller | Combined | −0.000450 | [−0.000953, −0.000044] | 6 / 36 / 1 |
| Wider | 20B | +0.000671 | [+0.000140, +0.001333] | 2 / 32 / 9 |
| Wider | Combined | +0.000141 | [−0.000078, +0.000524] | 3 / 39 / 1 |

Both budgets were also replayed on the **same 48 schedules** per law.
The selected coefficients remained frozen. We reproduced all original
event scores and checked the 62,208 event scores in this replay against
an independent quadrature integration. The maximum absolute difference
was \(1.18\times10^{-7}\) NMSE. These include repeated forecasts whenever
different draws or methods chose the same equation.

| Budget | In full library? | Deterministic | GPT-OSS-20B | Combined |
|---|---|---:|---:|---:|
| Smaller | Yes | 0.035950 | 0.047321 | 0.038898 |
| Smaller | No | 0.006207 | 0.006529 | 0.005820 |
| Wider | Yes | 0.024687 | 0.031590 | 0.027011 |
| Wider | No | 0.002350 | 0.003033 | 0.002503 |

When allowed to pool the twelve new terms across the two blocks at
36,051 subsets, the smaller comparison outside the library gives
0.006612, 0.006849 and 0.006028 respectively. As a different cost
comparison, deterministic search given the CPU time of the inference
request scored 0.001927 on this group. This last comparison allows
different numbers of fits and is hardware dependent. The archived
controls are in the controls field of summary.json.

## 4. Separate check on the earlier 24-equation pilot

We also recovered the *actual* deterministic candidate sets for the two
earlier panels from PHASE_C_COMPACT_DEPENDENCIES.md. At that time the
deterministic expansion consisted of three curves of the inferred
direction, alongside the common starting terms. Each method could mix
any three of its own terms. The column labeled “Choose” uses the
earlier rule that runs both searches and selects by training loss.

| Pilot | Exact rate offered to deterministic fit? | Equations | Deterministic | Guided 20B | Choose |
|---|---|---:|---:|---:|---:|
| Both panels | Yes | 7 | 2.79 × 10⁻¹⁷ | 0.034080 | 2.79 × 10⁻¹⁷ |
| Both panels | No | 17 | 0.006858 | 0.005838 | 0.005646 |
| Crossed | Yes | 6 | 3.05 × 10⁻¹⁷ | 0.039760 | 3.05 × 10⁻¹⁷ |
| Crossed | No | 6 | 0.003435 | 0.002555 | 0.002458 |
| Random | Yes | 1 | 1.20 × 10⁻¹⁷ | 1.20 × 10⁻¹⁷ | 1.20 × 10⁻¹⁷ |
| Random | No | 11 | 0.008725 | 0.007628 | 0.007386 |

The six covered crossed equations used sine, tanh or Gaussian of the sum
or difference, precisely the constructions that motivated the deterministic
rule. The seventh was \((X^2-Y^2)^2\), expressible by three terms in the
starting library. On the 17 outside, the largest improvement came from
\(\sin(\tanh X-Y^2)\). This equation accounted for 83% of the net 20B
advantage. Excluding it leaves 0.003195 versus 0.003011 for deterministic
and 20B. These two pilot panels used one draw per equation, different
numbers of subsets and, for “Choose”, extra work. We keep them separate
from the equal-budget comparisons.

## 5. How membership was checked

The generating equation for each synthetic law was

\[
\dot y=0.12+0.35u-0.31v-0.45y+g\{H(X,Y)-H(0,0)\},
\qquad X=s\tanh u,\quad Y=s\tanh v,\quad s\in\{1,3\}.
\]

The graph and decay were fixed. For catalogue \(D\) we ask whether
there are real coefficients and at most three columns \(J\subseteq D\)
such that, identically in the inputs,

\[
H(X,Y)=b_0+b_1u+b_2v+\sum_{j\in J} c_j\phi_j(u,v).
\]

We can absorb centering and the nonzero gain in the free coefficients.
Changing scales, swapping arguments, repeating arguments and summing
terms all count when the original grammar allows them. Coverage concerns
the ideal mathematical functions. A near-zero forecast error alone cannot
establish it.

**Positive cases.** The evaluator uses the project's restricted expression
parser. It checks identities by rational normalization, expanding products
and recognizing symmetries. It records the exact coefficient, binding
and scale of each term in a witness. Failure to find an identity triggers
an independent exclusion check.

**Actual and possible blocks.** Recover the precise allocator outputs for
each input direction and its fallback. Retain allowable block boundaries.
On 60 dyadic input pairs, evaluate the terms and truth with 130 decimal
digits of interval precision. Remove only symbolically redundant extra
columns. Eliminate the affine columns and the entire allowed block by
interval pivoting. A residual interval excluding zero disproves
representability even without the three-term limit. An exact legal
identity is required to count a positive. Larger pre-truncation rosters
get additional evaluation points. The classification is repeated with
an independently seeded set of points.

**Full library exclusions.** For each unresolved law, take seven dyadic
pairs of compressed inputs and eliminate the three affine columns and
the true function. Nonzero pivots certify their independence. Every
candidate column becomes a three-vector. A representation with up to
three terms would imply some triple of these vectors is linearly
dependent. Thus independence of every triple rules it out.

For fixed vector \(i=(x_i,y_i,z_i)\), calculate for all \(j>i\)

\[
r_{ij}=\frac{x_i z_j-z_i x_j}{x_i y_j-y_i x_j}.
\]

If the denominators are nonzero and the ratios are distinct, cross
multiplication gives \(x_i\) times a nonzero three-column determinant
for each pair \(j,k\). This checks all 2,576,142,380 triples of 2,492
columns per excluded law by sorting ratios in \(O(p^2\log p)\) time
and \(O(p)\) extra space for \(p\) columns, at fixed precision.

For the sort, normalize each projected vector to coordinates of magnitude
at most one. Bound coordinate error by \(2/S\), \(S=2^{192}\), using interval
enclosures and integer centers. Each minor has error at most \(8/S\).
The stored denominator has magnitude at least \(2^{-40}\), and the
numerator has magnitude at most two, so the absolute error in the ratio
times \(2^{80}\) is less than \(2^{-26}\). Integer floors separated by
at least two certify strict separation. Ambiguous pivots, small denominators,
overlap or conflicting labels halt the audit. These computational
certificates rely on the interval arithmetic implementation. Both
point sets agreed for every law.

## Reproduction

Run from the repository with the original experiment checkpoints and
the project environment including mpmath 1.3.0. The first two commands
after the path definitions evaluate membership independently of the
fitted scores. Each expensive stage resumes its verified checkpoints.

~~~bash
p=output/20b-equal-budget-20261221
c=output/20b-coverage-20261221
python -m scripts.equal_expansion.coverage_run "$c/main"
python -m scripts.equal_expansion.coverage_run "$c/repeat" --seed 881205
python -m scripts.equal_expansion.coverage_join "$p" "$c"
python -m scripts.equal_expansion.coverage_replay "$p" "$c"
python -m scripts.equal_expansion.coverage_sources "$p" "$c"
python -m scripts.equal_expansion.coverage_controls "$p" "$c"
python -m scripts.equal_expansion.coverage_pilot output/20b-interaction-evidence-20261221 "$c"
python -m scripts.equal_expansion.coverage_report "$p" "$c"
(cd "$c/report" && shasum -a 256 -c SHA256SUMS)
~~~

The archive expansion-coverage.zip contains an offline HTML report,
the 72 equation records, 1,296 paired method and repetition records,
the exact fitted coefficients, schedule-level scores, paired summaries
and coverage certificates. A separate pilot.csv contains the earlier 24
records and requires the earlier pilot checkpoints to regenerate.
The report's equation numbers are one-based.
The certificate files retain the original zero-based indices. To reproduce
the entire upstream search see PHASE_C_EQUAL_EXPANSION_RESULTS.md.
