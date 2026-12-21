# What can the family proposer infer from separate error averages?

[Analysis code](../scripts/curve_families/information.py) · [Tests](../tests/test_curve_family_information.py) · [Original comparisons](PHASE_C_FAMILY_PROPOSAL_TRIAL.md)

The prompt gives counts and mean errors for five ranges of each source
and five intervals of progress through a training event. Different
interactions can be invisible even with exact averages. There is a
simple example with six trajectories. Use all combinations of
\(u\in\{-1,1\}\) and \(v\in\{-1,0,1\}\), constant within each trajectory,
with the same time grid and the initial state zero. Consider

\[
    \dot y=-y+h(u,v), \quad
    h_1=uv,\qquad h_2=\sqrt3\,u(v^2-2/3).
\]

Relative to the zero solution each trajectory has error
\((1-\exp(-t))h\). Both models give zero mean error for every value
of either input, and at every time. They have identical RMS error.
Yet their response vectors are orthogonal. A scalar multiple of one
response cannot explain any of the other. This example directly
uses two smooth ODEs.

## An exact bound for the local score

Hold the fitted ODE, initial observations, external signals and the
sampling grid fixed. Stack post-start observation minus prediction in
output standard deviations into \(r\). Let \(W\) multiply each row by
\(1/\sqrt{n m_j}\) for \(n\) events and \(m_j\) post-start samples in
event \(j\). For one candidate addition, compute its trajectory derivative
\(z\) with respect to its coefficient at zero. Remove the part of \(Wz\)
that can already be obtained by changing existing output gains. Denote
the remainder by \(v\). Fitting the new gain in the linear approximation
reduces the loss by

\[
 (d^\top r)^2,\qquad d = Wv/\|v\|.
\]

Take this score as zero if the residualized direction vanishes. This is
the [existing first-visit criterion](../scripts/curve_families/search.py).
A full nonlinear fit and its constraints can change the ranking.

Any collection of exact linear summaries determines the projection
\(r_0=QQ^\top r\), with \(Q\) an orthonormal basis for their vectors.
Given also the RMS error and the fixed initial residuals, the unreported
part has known length \(\rho=\sqrt{\|r\|^2-\|r_0\|^2}\). Write
\(c=d^\top r_0\) and \(a=\rho\|(I-QQ^\top)d\|\). Then

\[
  \max(0,|c|-a)^2 \ \le\ (d^\top r)^2 \ \le\ (|c|+a)^2 .
\]

Cauchy–Schwarz gives the outer limits for the signed product. With at
least two unconstrained coordinates, rotating the missing part in the
orthogonal complement attains every point between them. Both endpoints
are therefore sharp **for one term** under these summaries. They need
not be attained jointly across terms. Sign restrictions, smoothness or
a requirement that an alternative trajectory have its own generating
ODE can narrow the range. Rounding the reported averages can widen it.

## What happened with the saved parents?

We reproduced every first-visit ranking for the ten-family library.
For each of the 11 eligible variants we also constructed a different
residual vector that favors a different family. Seven required only a
reflection of the missing part and four used rotation. We kept the
input signals, starts, proposed equations, fitted parent, binned sums,
error norm, observed mean and variance, and the training loss gradients
for the free parent coefficients fixed to numerical precision. The
rounded means and counts agreed exactly. All examples respected the
recorded output sign domains. These alternatives show a limitation
of the information in the prompt. They need not be trajectories of a
second scientific model or produce the same fitted parent if trained
again.

For instance, in the reactor training example the leading family
\(X^2Y^2\) scored 0.00010176 and \(XY\) scored 0.00007348. After reflection,
the same families scored 0.00005508 and 0.00006402. The best assignment
of arguments can change within a family. Here every assignment of the
previous winner lost to at least one assignment of the new winner.

## Would signed response information help?

For each summary we reconstructed the least-norm residual consistent
with its linear measurements and used it to nominate one family from
the wide library. The algorithm then picked the best assignment within
that family using the actual residuals. This isolates the loss from
choosing the family. We give the reconstruction procedure the full
geometry of the candidate responses. A language model given a text
prompt has less information. No 20B reply or held-out measurement
entered this diagnostic.

For each test we report the proportion of the best available **local
loss reduction** retained. The panel mean weights the six distinct
sets of numerical trajectories equally. The last three columns are
separate simulated systems with nonlinear forcing. In a fourth linear
system, the original ranking found no appreciable gain.

| Information about the residual | Top family on variants | Variant mean | Panel mean | Product | Attenuation | Oscillation |
|---|---:|---:|---:|---:|---:|---:|
| Separate bin sums | 3/11 | 68.8% | 67.4% | 99.9% | 11.3% | 8.7% |
| Signed scores for \(X, XY\) | 10/11 | 98.8% | 98.9% | 100% | 13.3% | 12.8% |
| Both | 11/11 | 100% | 100% | 100% | 13.3% | 12.8% |
| Both plus \(X^2Y\) | 11/11 | 100% | 100% | 100% | 92.7% | 100% |

A signed score is \(d^\top r\) for one legal assignment. It accounts for
the trajectory's response over time. For example, \(XY\) asks whether
a rate proportional to the product of two normalized variables would
reduce the remaining error, and in which direction. It can detect
dependence hidden by cancellation within separate averages. This does
not require optimizing a new model.

Adding \(X^2Y\) was an exploratory follow-up after observing the failures
on attenuation and oscillation. It uses more measurements. In these two
controls the true rate is odd in one argument and even in the other.
The linear and product scores can miss that dependence. On the benchmark
variants the full summaries use 27 to 55 independent measurements before
this extra step, then 43 to 101. No method here guarantees identification
of the true equation. All scores refer to a fixed library and one
linearized step. The diagnostic computes the complete candidate geometry,
so it establishes neither a speedup nor an advantage from showing these
measurements to an LLM.

## Reproduction

Use the [original fixed controls](PHASE_C_FAMILY_EXPANSION.md) through
the synthetic control step. Then run the command below. Repeating it
verifies and reuses the saved per-case checkpoints.

~~~bash
python -m scripts.curve_families.information --source "$STUDY" --root "$A/information-controls"
~~~

The training-only summary digest begins with `9a2ea134e1cdfe5d`.
The new calculation does not modify the existing requests or participate
in choosing any benchmark prediction.
