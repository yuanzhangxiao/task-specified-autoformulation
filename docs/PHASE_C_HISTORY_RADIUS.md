# What information did the omitted intervention supply?

The [single-feature example](PHASE_C_HISTORY_EVIDENCE.md) asks whether
one measured or filtered input left a previously occupied interval. Here
we use **joint histories**. All coordinates may be within range even when
their combination has never occurred. The result measures one particular
source of uncertainty. It is not a cutoff on acceptable prediction error.

## A conditional minimax calculation

Let \(b\) be a fixed causal model output. Normalize time by a typical
training duration and normalize the input by its maximum departure from
the median initial input on those runs. Let \(z\) collect this input and
seven filtered versions, \(\dot m_i=k_i(u-m_i)\), \(m_i(0)=0\), at rates
\(1,2,4,\ldots,64\) per typical duration. Denote by \(S\) the union of the
continuous curves \(z_j(t)\) over the fitting events. No observed responses
are used to construct \(S\).

Consider a possible missing mechanism with a bounded effect

\[
 y_h=b+\sigma p_h,\qquad \dot p_h=k(h(z)-p_h),\quad
 p_h(0)=0,\quad |h|\le 1,\quad
 \operatorname{Lip}_\infty(h)\le L,\quad h|_S=0.
\]

Here \(\sigma\) is the fitting output SD. The diagnostics set \(k=16\)
and show \(L=1,4,8\) to expose sensitivity. These are explicit effect-size,
memory and regularity assumptions. They are not learned from omitted
outputs. The class of missing effects is larger than the sparse equation
grammar used to construct the device models.

For any requested schedule, set
\(h_*(z)=\min(1,L\,d_\infty(z,S))\) and integrate the same filter to get
\(p_*\). Evaluate on all post-start knots, with weights summing to one.
Then the additional minimax forecast loss in squared training SD is exactly

\[
 \inf_g\sup_h\sum_i w_i
 \left(\frac{g_i-b_i}{\sigma}-p_h(t_i)\right)^2
 =\sum_i w_i p_*(t_i)^2.
\]

**Proof.** Distance to a nonempty set is 1-Lipschitz. Both \(h_*\)
and \(-h_*\) are admissible and reproduce the same training trajectories.
Their average squared loss for any center \(g\) equals the right hand side
plus the squared distance of \(g\) from \(b\) in training SD units.
At least one alternative has at least this average loss. Conversely every
\(h\) is bounded pointwise by \(h_*\) in magnitude, since \(h=0\) on \(S\).
The causal filter has a nonnegative kernel. Thus \(|p_h|\le p_*\)
at every instant and \(g=b\) attains the bound. The same two functions
attain it simultaneously on any collection of requested schedules.

The center is treated as known to isolate only the indeterminacy of this
additional effect. If it fits imperfectly, the alternatives have the same
training residuals and likelihood for an error model depending only on
those residuals. For an exact noiseless identification statement, start
from any exact causal explanation and allow this extension. The formula
is neither a lower bound on the actual simulator's error nor a posterior
probability. An unresolved graph, hidden onset, unstable phase or poor
fit can yield a much larger error. Repeating an input gives zero for this
diagnostic even if prediction remains difficult for other reasons.

## Computation and approximation

The [code](../scripts/graph_diagnosis/radius.py) treats supplied samples as
piecewise linear. On a ramp of slope \(s\) a filter derivative equals
\(s+(m_i'(0)-s)e^{-k_i t}\) in local time. A bound on the joint speed is
the largest magnitude among \(s\) and all initial filter derivatives.
Split each ramp into cells so every point is at most \(\delta\) from its
midpoint in feature space. Evaluate the filters at the midpoints using
their analytic solutions.

Let \(D\) be the nearest distance from the current request midpoint
to the set of training midpoints in the infinity norm. If their radii are
\(r\) for this cell and at most \(r_S\) for the training cells, then
\(\max(0,D-r-r_S)\le d_\infty(z(t),S)\le D+r\) over this entire cell.
Apply \(x\mapsto\min(1,Lx)\) to the endpoints. The exact response to
each stepwise envelope is an exponential update. The width of the
resulting squared loss interval is at most \(6 L\delta\) in exact arithmetic,
using the filter's unit gain and \(p_*\in[0,1]\). The implementation adds
a small distance margin for roundoff and uses double precision. It does
not implement verified interval arithmetic. A typical check is to repeat
at four times the resolution and require overlapping intervals.

For \(d\) features, \(N\) training cells and \(M\) query cells, storage is
\(O((N+M)d)\) with a fixed number of sensitivity settings. One can always
compute the distances in \(O(MNd)\) time. The implementation indexes the
training points in a k-d tree. Its speedup is data dependent. The
number of cells is bounded by the original number of ramps plus the
sum of their speed bounds times duration divided by \(2\delta\).

## Reproduce on a public packet

~~~bash
python -m scripts.graph_diagnosis.coverage "$PUBLIC" --root "$OUT/dense"
python -m scripts.graph_diagnosis.coverage "$PUBLIC" --delta 0.00048828125 --root "$OUT/check"
~~~

Internal assignments use the two existing sets of four groups and each
single deletion. For a new set of commands pass an input-only JSON list
with `--external`. A constant training command without a usable scale
requires a separate analysis. The current adapter accepts one driving
signal. The proof works for any finite set of history features for which
the continuous trace and query distances can be bounded.
