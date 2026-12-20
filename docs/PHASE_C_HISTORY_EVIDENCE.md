# What the training record can rule out

20 December 2026. All calculations use public fitting data. The primary
diagnostic uses all available events. Optional omissions ask separate
questions about robustness. Neither is an acceptance threshold.

## A pre-fit bound for entire families

Suppose the initial measured output is available, unobserved preparation
is common and the inputs are piecewise linear through common knots.
At knot \(i\), form the matrix with one row per event, consisting of
one, the starting reading and every input knot through \(i\).
Let \(V_{d,i}\) be the span across events of all componentwise products
of at most \(d\) columns, including the constant. For any response which
is polynomial of degree at most \(d\) in its available history,

\[
 \sum_i \|Y_i-\widehat Y_i\|^2
 \ \ge\ \sum_{i>0}\|(I-P_{V_{d,i}})Y_i\|^2 .
\]

This is sharp if each time has an independently chosen polynomial.
An ODE need not attain it. The right side is just the least squares
residual under a larger causal model class. Divide by the number of events,
the number of knots after initialization and the pooled variance of the
fitting targets including their starts. For degree one the bound applies
to **every affine state-space system** with affine initialization and
readout, even with time-varying shared coefficients and arbitrarily many
hidden states. The solution is affine in the initial value and the input
history. The degree is about the map to observations. A quadratic ODE can
generate an input-output map of unbounded polynomial degree.

The [algorithm](../scripts/graph_diagnosis/history.py) keeps a basis across
events. A new input column outside the span triggers new product spaces.
Products of a basis suffice by multilinearity. Their ranks cannot exceed
the number of events \(N\). There are at most \(N\) rank increases for the
original design. With one input and \(T\) samples a conservative bound is
\(O(d N^5+dTN^2)\) scalar operations, including orthogonalization. Exact
integer products and rational projection on the recorded binary64 values
avoid an arbitrary rank threshold. Bit lengths can grow. The implementation
limits this calculation to 40 aligned events and degree four. Above that
it reports the absence of a bound. With noise, applying this bound to noisy
measurements alone does not exclude the corresponding noise-free model.

| Training panel of 16 events | Minimum possible NMSE in this relaxation |
|---|---:|
| Affine response to input history | 0.293940 |
| Through degree 2 | 0.090961 |
| Through degree 3 | 0.031789 |
| Through degree 4 | 0.000000030 |

The earlier selected nonlinear graph gets 0.062040 on these events. The
first two rows therefore prune competitors if the goal is to beat this
fit. A small bound for degree four says little about existence of a good
low-dimensional ODE. By the end the relaxed span has rank 16.

## How an omitted input can defeat otherwise correct fitting

Independently of the output, normalize time by the median fitting duration
and the input by the largest departure from the median starting input.
Compute seven stable memories \(m_k'=k(u-m_k)\), starting at zero, with
\(k=1,2,4,\ldots,64\). For each of the command, the memories, and their
pairwise differences, record its range over the **complete** fitting
trajectories. Within each linear segment, a memory derivative is
\(s+A e^{-kt}\), where \(s\) is the input slope. Differences have at most
one isolated stationary point per segment. The code checks that point as
well as the knots and widens the range by \(10^{-10}\) in normalized units.
This calculation uses ordinary floating point, without certified interval
rounding.

For each range edge form a signed excess \(v\), positive outside the range.
Before seeing another command we have a fixed collection of alternatives.
One extra latent state follows

\[
 p'=16(H(v)-p),\qquad p(0)=0,\qquad
 H(v)=\frac{[v]_+^2}{[v]_+^2+(1/8)^2}.
\]

For an existing model with output \(y\), consider two readouts
\(y\pm\sigma p\), with \(\sigma\) the fitting output standard deviation.
If necessary use the measured output as a state and substitute
\(y=Y\mp\sigma p\) in the original system. The new signed effect does not
change any training solution. Within this extended class both hypotheses
have exactly the same training likelihood under a shared observational
law. For a query their mean predictions are separated by \(2\sigma p\).
For any point predictor, the larger of its two possible NMSEs against
these hypotheses is at least the mean of \(p^2\), by the squared-distance
identity. At each output knot we lower-bound \(p\) by integrating the
minimum nonnegative forcing on each preceding interval. Taking the maximum
over the predefined alternatives preserves that worst-case interpretation.

This is a **conditional ambiguity example**. The alternatives need not be
true. Their amplitudes, timescales and widths specify the premise of the
bound. It gives no lower bound on actual prediction error, and does not
establish ambiguity inside a more restrictive two-graph comparison.
The example uses a continuously differentiable, piecewise analytic
threshold. With strictly analytic equations, replace \([v]_+\) by
\((v+\sqrt{v^2+\epsilon^2})/2\). On the training range the response is then
at most \(16\epsilon^2\) in units of \(\sigma\), giving arbitrarily close
training curves but no exact equality claim. These examples are external
diagnostics, never fitted corrections.

The [implementation](../scripts/graph_diagnosis/support.py) found departures
in 6/16 ordinary omissions and 7/16 grouped omissions. Some excursions are
tiny. In the ordinary omission the sustained negative command takes the
rate-four memory 0.493 outside its fitted range. This pair of extensions
alone gives a conditional worst-case bound of 0.490 NMSE. The short negative
pulse stays inside all 36 ranges, including when omitted by itself. That
inconclusive result leaves open other unobserved combinations and phase
dependence. The two public descriptions yield identical bounds.

## Reproduce

Supply a directory with the public text and training packet to each run.
The first command uses all rows. The second adds four original omissions,
four omissions of similar commands and individual deletions. Use
`--no-groups` when grouping is inappropriate. Repeat to resume.

~~~bash
python -m scripts.graph_diagnosis.panel --root "$OUT/all" "$PUBLIC"
python -m scripts.graph_diagnosis.panel --singles --root "$OUT/design" "$PUBLIC"
~~~

This version is for a single signed target, one supplied input and shared
hidden preparation as checked by the public feedback contract. It has no
rules keyed by name, event number or input duration. All known development
results informed the research question. The diagnostic does not inspect
official validation or test records.
