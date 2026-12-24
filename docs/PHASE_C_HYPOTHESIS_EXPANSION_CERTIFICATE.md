# What new equations can the qualitative predictions require?

This is a statement about the [declared mathematical class](PHASE_C_HYPOTHESIS_EXPANSION_DESIGN.md).
It applies to any signed pathway with these assumptions. It was derived
after seeing the original qualitative claims and before examining the new
equation answers. It does not test the truth of physiological names.

## A feasibility result independent of the benchmark

Assume $F,R,D$ are finite rational functions on $[0,\infty)$, zero at zero,
strictly increasing with positive derivative on $(0,\infty)$, allowing
$D\equiv0$. The speed $a$ is finite and continuous there, positive away
from zero and nonnegative at zero. With $g,\tau>0$ and zero initial
deviations, put $h=R(z)+D(x)$. The hidden state approaches $gF(x)$
through $n=1$ or $2$ equal serial stages at rate $n a(x)/\tau$.
Treat a jump as the primary observation at either pulse edge. Require
each specified property for all positive gains, time scales, step sizes
and pulse durations. Unknowns do not constrain any property.

**Proposition.** Exactly 16 fully specified prediction triples and 54
partial or complete triples are possible out of 48 and 100, respectively.
The 96 combinations in the deterministic control realize every possible
triple. More complicated functions within this class can change forecasts
and scientific meaning, yet cannot increase this coverage.

**Proof.** The steady response $R(gF(x))+D(x)$ is strictly increasing, so
doubling the positive step cannot leave the response unchanged. If $D$
is nonzero, both edges jump. If $D=0$, neither jumps. For a step of
amplitude $b$, write $K=gF(b)>0$ and $s=na(b)t/\tau$. The last state is
$K(1-e^{-s})$ for one stage and $K[1-(1+s)e^{-s}]$ for two. Hence two
stages always start flat. With one stage a flat start is equivalent to
$R'(0)=0$.

Immediately after shutoff, zero speed at the origin makes the memory
stationary. Otherwise the one-stage rate is negative. With two stages,
the penultimate minus the last state is $Kse^{-s}>0$ at shutoff
and the last rate stays positive. Composition with $R$ preserves these
strict slope signs at positive state values.

Consequently a flat onset with a declining response requires one stage
and $R'(0)=0$. Near zero, write $F(b)\sim c b^p$ and
$R(v)\sim d v^q$ with $c,d>0$, $p\geq1$, $q\geq2$. For fixed $g>0$,
the doubling ratio tends to $2^{pq}\ge4$. An exactly twofold or
sub-twofold increase for every step is impossible.

The attainable triples and elementary witnesses follow. The table uses
$v$ for the argument of each map. Use $D=0$ unless otherwise stated.

| Onset | After | Stages | Speed | Allowed doubling |
|---|---|---:|---|---|
| Jump | Jump | 1 | $1$ | All three increases, take $D=F$ |
| Nonzero slope | Declining | 1 | $1$ | All three increases |
| Nonzero slope | Stationary | 1 | $v$ | All three increases |
| Flat tangent | Rising | 2 | $1$ | All three increases |
| Flat tangent | Stationary | 2 | $v$ | All three increases |
| Flat tangent | Declining | 1 | $1$ | Greater than twice only |

For each of the first five rows take $R(v)=v$ and
$F(v)\in\{v/(1+v),v,v^2\}$ in increasing order of the doubling
category. In the last row take $F(v)=v$ and $R(v)=v^2$. This gives
$5\cdot3+1=16$. Projecting those triples onto all subsets of their
fields gives 54 distinct partial or complete statements. The test suite
checks all 100 against both the necessary exclusions and constructive
witnesses. The counts concern the interface. Changing the assumptions
can change the counts.

## Checking a submitted expression

Only a bounded arithmetic grammar is accepted. Each division is checked
before simplification, and the derivative and domain checks use exact
rational polynomial arithmetic and Sturm's rule. The runtime evaluates
the sign of

$$
R(ty)-2R(y)+D(2x)-2D(x),\qquad
t=\frac{F(2x)}{F(x)},\quad y=gF(x)>0.
$$

Clearing positive denominators gives a polynomial in $y$ whose
coefficients are polynomials in $x$. Identical zero proves exact doubling.
A common strict sign of all nonzero coefficients for positive $x$
proves a strict direction for every $y>0$. The code also checks a small
rational grid for counterexamples. The polynomial rule is sufficient.
Mixed signs without a witness leave this formula unresolved, even
though feasibility of the qualitative triple itself is decidable.

For example, $R(z)=z^2/(1+z^2)$ and $F(x)=x$ produce a flat onset and
immediate decline with one stage and constant speed. At unit gain, the
step from 1 to 2 gives a ratio of 1.6. At very small steps the ratio
approaches 4. A claim about a specified dose can be defensible even when
the same unqualified claim fails the universal test.

**Implication for model construction.** First check feasibility cheaply.
For each feasible triple, the deterministic constructor already has an
example. The remaining empirical question for an LLM is whether a
*different shape with the same qualitative predictions* improves the
observed response or offers a more informative hypothesis. When the
triple is infeasible, ask which assumption, response range, or meaning of
a measurement should change. Avoid dropping a constraint silently.
