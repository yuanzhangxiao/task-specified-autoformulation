# Choosing the argument of a proposed function

A proposer can suggest \(F(T)=\exp(-T^2)\cos T\) without knowing whether
\(T\) should be a single driver, a sum or a product. The [argument search](../scripts/function_arguments/search.py)
answers that narrower question at an equation and pair of drivers chosen
upstream. It can return an empty list. The caller decides whether to request
more operations, refits the joint ODE and checks the scientific requirements.

For example, in a synthetic control the six original operations explained
97.93% of the remaining squared error at the best setting. Supplying only
the composition above let the algorithm choose \(T=3X-1.5Y\), explaining
100%. This control supplies the right operation deliberately. It checks
whether the runtime can use an extra operation. It cannot measure how often
a language model proposes one.

## Interface

~~~python
from scripts.function_arguments import normalize, numerical, rank, symbolic

result = rank(operations, x, y, residual, nuisance, groups,
              limit=3, projection=projection)
for row in result["ranked"]:
    term = row["term"]
    samples = numerical(term, x, y)
    expression = symbolic(term, bounded_x, bounded_y)
~~~

- Supply normalized training coordinates \(X,Y\in[-1,1]^m\). Supply the
  same vector twice for one driver. Both symbolic expressions must remain
  bounded when simulating a new event. The caller owns the normalization.
- Each of the \(n\) rows has a signed residual (measurement minus prediction),
  a row of adjustable directions \(N\) and a group identifier. Keep a whole
  event together. Use one group for identical experimental designs if they
  should be omitted together. Use signed residuals of shape \((n,)\) or
  \((n,1)\) for one gain shared across outputs stacked by row. A matrix
  \((n,d)\) fits a separate gain per column. Include an intercept in \(N\)
  only when adjustable, and use \((n,0)\) for no adjustable coefficients.
- The optional \(n\times m\) matrix \(P\) maps a rate correction to changes
  in the observations. For example, each column can propagate one unit of
  forcing through a latent differential equation and onward to the measured
  outputs. Without it \(P=I\). Apply the same row weights to the response,
  nuisance and projection before calling. All rows contribute to pooled
  squared loss. Per-event QR of \([r,N,P]\) preserves every such loss when
  the response is included in the factorization.
- The [expression reader](../scripts/function_arguments/terms.py) accepts
  `sigmoid`, `sigmoid()`, `sigmoid(T)` and bounded compositions of
  registered operations on \(T\). A term contains exactly `operation`,
  `template` and a list of real `settings` in the order of the parameters
  actually present. For example `log(1+C*T**2)` with `A*X` uses \(A,C\).
  An outer gain is fitted later. The solver evaluates \(F(T)-F(0)\).
  No proposal can supply code, driver names or a callback.
- `diagnostics` records rejected and duplicate operations, unusable grid
  settings, lack of independent evidence across events and the best
  positive score among fixed sums and products, when available. The
  `in_sample` value profiles all rows together. Only `score` ranks the
  proposals. The score is a local spending decision. It has no posterior
  probability or significance interpretation.

## Finite search and numerical checks

Use the [existing grid](../scripts/shape_arguments/screen.py) of 18 argument
templates. The five monomials are \(X,Y,X^2,Y^2,XY\). Try each alone,
each pair in a weighted sum, \(AX+BY+CXY\), and both orientations of
\(AX/(1+B^2Y^2)\). There are 1,448 settings per ordinary operation.
A repeated driver restricts the menu to \(AX,AX^2,AX+BX^2\). An optional
shape coefficient \(C\) takes values \(\pm0.5,\pm2\) and excludes the
three-coefficient argument to avoid accidental parameter sharing. These
constants are search choices, with no claim of continuous optimality.

Every admitted setting must pass the [coupled solver's interval checks](../scripts/coupled_revision/operators.py)
on the full coordinate box, even for a repeated driver. The checks bound
intermediate expressions and reject possible poles, unsafe powers and
unsupported functions. We also exclude a possible zero norm in `hypot`
because its derivative is undefined there. For \(\lvert v\rvert<10^{-3}\)
the symbolic solver uses the Taylor series of \(\sin(v)/v\) through order
six to keep the derivative finite even for subnormal values. An absolute
value uses CasADi's zero subgradient at the kink. Conservative intervals can discard valid
expressions. The deployment checks concern domains and size, with numerical
agreement tested separately. They cannot guarantee stable ODE integration.

## What the ranker optimizes

For a fixed probe \(v=P[F(T)-F(0)]\), omit a training event \(e\). Fit
\(r\simeq N b\) on the remaining rows and predict the omitted rows.
Repeat for \(r\simeq N b+v\gamma\), using a shared signed gain per response.
Let the two omitted squared errors be \(L_{0e}\) and \(L_{ve}\).
Rank by the fraction of error removed

\[
 S(v)=1-\frac{\sum_e L_{ve}}{\sum_e L_{0e}} .
\]

For each eligible operation and template keep its highest scoring setting.
Require \(S>10^{-12}\) and a relative improvement above \(10^{-12}\)
on at least two events. Tie scores at 12 decimal places, prefer fewer
settings, then template and proposal order. Fill the budget in this order,
skipping near-identical projected directions up to sign
(absolute cosine above \(1-10^{-8}\)). This optimizes the first choice
within the eligible finite search, without solving a joint subset problem.

The [implementation](../scripts/function_arguments/evidence.py) avoids
solving a new regression for each candidate and event. Let \(Q\) be an
orthonormal basis of the adjustable directions and \(H=I-QQ^\top\).
Write \(z=Hv\) and \(u=Hr\). On event \(e\), set
\(D_e=I-Q_e^\top Q_e\) and
\(B_e=I+Q_e D_e^{-1}Q_e^\top\). Removing those rows from the normal
equations changes the Gram matrix of \(Q\) from \(I\) to \(D_e\).
Since \(Q^\top u=Q^\top z=0\), the remaining right hand sides for
these two columns are \(-Q_e^\top u_e\) and \(-Q_e^\top z_e\).
Thus the omitted residuals for the separate regressions on \(Q\) are
\(B_e u_e\) and \(B_e z_e\). Profiling out the remaining nuisance
coefficients gives

\[
 \gamma_{-e} =
 \frac{z^\top u - z_e^\top B_e u_e}
      {z^\top z - z_e^\top B_e z_e},
 \qquad
 L_{ve}=\|B_e u_e-(B_e z_e)\gamma_{-e}\|_F^2 .
\]

This equals the explicit omitted-event least-squares solution when the
retained columns are identified. The largest work per probe with \(k\)
nuisance directions and one response is \(O(nk)\) for the deletion
updates plus \(O(nm)\) for a dense projection if supplied. The small
\(D_e\) solves are shared. Numerical checks remove directions explained
by refitting, flat terms at rounding precision, and settings with
insufficient remaining variation after any event is removed. A loss of
nuisance rank in a fold, fewer than two groups or a fully explained
residual returns no nomination.

## What transfers to an event excluded from the search?

The [nested control](../tests/test_function_arguments_controls.py) uses a
linear cascade \(\dot z=p-z,\ \dot w=z-w\), starting at zero. Only \(w\)
is measured. Each of eight synthetic events applies 12 successive driver
pairs for three intervals each, with step 0.4. The code computes the
exact response to piecewise constant forcing and adds independent Gaussian
noise of standard deviation 0.025 to \(w\). On top of an adjustable
affine rate, both arms get the same sine operation and one joint linear
refit. One arm permits only a weighted sum or product. The other searches
all 18 templates. The constants below lie between grid settings.

Omit each event **before** ranking on the other seven, then score on the
untouched event. Each cell is the reduction in pooled outer squared error
relative to refitting the affine rate alone. Higher is better.

| Added rate | Sum or product | Full argument search |
|---|---:|---:|
| \(\sin(2.15X-1.3Y+2.4XY)\) | 61.66% | 79.50% |
| \(\sin(2.6X/(1+2.7^2Y^2))\) | 53.48% | 95.65% |
| \(\sin(2.1XY)\) | 98.62% | 99.10% |
| No additional rate | −2.50% | −3.64% |

For the product, all eight searches chose \(0.375X+1.5XY\) inside sine.
The better approximation used the wrong structure. With noise alone, all
eight searches found a positive internal score and the outer loss rose.
Screening many probes introduces selection bias. Keep the parent eligible,
test meaningful improvements in the coupled ODE, and recheck scientific
constraints. These four controls share schedules and one noise draw.

The earlier [argument experiment](PHASE_C_SHAPE_ARGUMENTS_RESULTS.md)
compared identical 20B suggestions and found lower mean forecast error
when the algorithm chose the arguments. A separate [trigger study](PHASE_C_FAMILY_PROPOSAL_TRIAL.md)
would have missed its only win over three fixed additions. In the [coupled
study](PHASE_C_COUPLED_REVISION_RESULTS.md) only seven of 84 final slots
changed. These results motivate a controlled comparison of when to ask.
A skipped request supplies no evidence that all useful functions were tried.

Run the deterministic synthetic checks from the repository root.

~~~bash
PYTHONPATH=src:. pytest -q tests/test_function_arguments*.py
PYTHONPATH=src:. pytest -qs tests/test_function_arguments_controls.py
~~~
