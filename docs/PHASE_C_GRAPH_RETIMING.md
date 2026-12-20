# How much of the error could timing alone explain?

20 December 2026 · Post-forecast diagnostic

We know the earlier event results and have inspected the shapes of the
trajectories. This diagnostic asks a narrower question about the **fixed
curves**. Even if we could see the omitted answers, could a small change
of timing align the entire prediction to the data? Use only after scoring
all numerical predictions. The model constructor, optimizer and forecast
selector never read the answers or the diagnostic. A time-changed path can
violate the ODE and the imposed input schedule. It is never a forecast.

## Specification

Let \(t_0<\ldots<t_n\) be a supplied grid and \(P\) the *piecewise linear
interpolation of the issued samples*. Divide each coordinate of \(P\)
and the observed \(Y_i\) by its fitting standard deviation. Use
\(\|v\|_m^2=\sum_{k=1}^m v_k^2/m\). Consider a continuous nondecreasing
map of the time interval to itself with fixed endpoints and bounded
displacement \(|\phi(t)-t|\le d\). **Use the same clock for every
output**, preserving their joint path. For each event bound

\[
 A_d=\min_\phi \frac{1}{n}\sum_{i=1}^n\|Y_i-P(\phi(t_i))\|_m^2.
\]

The identity is an admissible choice. The strongest improvement this
relaxation permits is at most the original loss minus a lower bound on
\(A_d\). This is conditional on a fixed sampled path. It does not limit
improvements from another ODE, new coefficients or separate output delays.

## Algorithm and guarantee

A clock is feasible at the samples exactly when \(s_i=\phi(t_i)\) is
nondecreasing, \(s_0=t_0,\ s_n=t_n\), and
\(s_i\in[a_i,b_i]=[t_i-d,t_i+d]\cap[t_0,t_n]\).
Sufficiency follows by linearly interpolating \(s_i\). In particular the
displacement bound holds between samples by convexity. The minimum exists
by compactness.

Subdivide each original time interval into \(2^r\) cells. For each sample
strictly between the endpoints, intersect each eligible closed cell
\([l_j,h_j]\) with \([a_i,b_i]\). Write \(L_{ij},H_{ij}\) for the ends
of the intersection. Minimize over **nondecreasing cell indices** by two
dynamic programs with the same recurrence

\[
 V_i(j)=c(i,j)+\min_{k\leq j}V_{i-1}(k).
\]

Initialize at zero cost, then add the fixed final loss and divide by \(n\).
Prefix minima suffice. Use the distance to the segment from \(P(L_{ij})\)
to \(P(H_{ij})\), squared in the specified norm, for the lower cost.
Use the squared distance to \(P(L_{ij})\) for the upper cost.

* **Lower bound.** Any feasible set of times can be assigned to ordered
  cells, with ties at boundaries resolved consistently. The projection
  cost can only be smaller. Two projected points in the same cell may be
  in the wrong temporal order. This is the only relaxation.
* **Attained upper bound.** For an ordered assignment, choose all left
  endpoints \(L_{ij}=\max(a_i,l_j)\). These are ordered because both
  arguments of the maximum are ordered. Thus there is a single feasible
  clock attaining this cost. The solver also checks the identity.
* **Convergence.** Bisection tightens both bounds weakly. Subdivision
  restricts the lower relaxation. The cell containing the old left endpoint
  still permits that endpoint, choosing the first intersecting child on
  ties. For a lower-optimal assignment take its left endpoints. Each
  standardized vector moves by at most \(\Delta/2^r\), where \(\Delta\)
  is the largest \(\|P(t_i)-P(t_{i-1})\|_m\). The triangle inequality
  bounds the difference in *root* losses by \(\Delta/2^r\). The computed
  bracket is often much narrower. This argument is in real arithmetic.
  Floating-point checks use tolerances and do not imply directed rounding.
* For \(K\) intersecting cells over the sample rows, the costs take
  \(O(mK)\) time, with \(O(mn2^r)\) preprocessing. The index scan is
  monotone or available by sorted searches. Worst case \(K=O(n^2 2^r)\).
  Recovering the optimizing feasible assignment costs \(O(K)\) memory.
  Keeping only the values requires just the last row and interpolated data.

## Evaluation plan

Apply the identical rule to both feedback graphs, the original model and
the primary choice wherever available, on all eight training packets in
the event-omission and input-group experiments. Report the unaltered error
and the interval for each attainable minimum. Set \(d\) to 5% of the horizon
for this comparison. This uses the duration fraction in the existing peak
criterion. It is a declared diagnostic scale, without a claim that 5% is
scientifically negligible on every system. Include complete events,
including those with no peaks. Check alternative widths on the hardest
feedback examples. Aggregate mean normalized squared errors before
computing fractions. Treat renamed duplicates as paired presentations.

## Additional check following the 5% result

The revised canonical two-output forecasts had a lower unaltered mean loss
than the lower bound for a 5% change to the earlier curves. As a stronger
check, also allow **any** common nondecreasing end-preserving clock. Give
it the entire horizon for its tolerance. Keep all other choices unchanged,
including the same two algorithms and the same events. This check is
retrospective. The 5% comparison is retained separately. Neither is used in
selecting forecasts.

## Findings on unchanged numerical forecasts

Each row includes all 16 omitted requests. The two right columns enclose
the lowest hindsight error attainable by a common change in timing. Each
trajectory gets its own clock. Bounds in the table are rounded outwards.
The device row marked “shared” precedes the addition of evidence from
constant intervals. For the grouped split, the delayed inhibitor alone
is also the choice when intervals are admitted.

| System and procedure | Actual NMSE | Clock within 5% | Unrestricted displacement |
|---|---:|---:|---:|
| T2 hard, earlier | .060436 | .031059–.031064 | .021204–.021225 |
| T2 hard, revised | .005755 | .002761–.002763 | .001769–.001772 |
| T2 hard, grouped, earlier | .115566 | .069499–.069505 | .046216–.046244 |
| T2 hard, grouped, revised | .010057 | .006161–.006163 | .004003–.004007 |
| Hard device, earlier | .846804 | .654526–.654640 | .483632–.483898 |
| Hard device, shared | .697826 | .312269–.312398 | .031122–.031246 |
| Hard device, delayed inhibitor | .396106 | .177959–.178029 | .045993–.046082 |
| Hard device, grouped, earlier | .994908 | .847837–.847886 | .518430–.518665 |
| Hard device, grouped, shared | .767495 | .389221–.389362 | .146475–.146743 |
| Hard device, grouped, delayed inhibitor | .501770 | .189721–.189824 | .014153–.014216 |

On canonical T2 hard the **raw new forecast** beats even the lower bound
for the best timing change to the previous joint path on 14/16 events,
or 15/16 with similar inputs grouped. The corresponding counts are 13
and 13 for the named perturbed task and 12 and 13 for the anonymous
perturbed task. The improvement changes the path through the two outputs.
These comparisons leave open whether separate delays for each variable
could be equally effective.

On the hard device the difference between the two displacement limits
is substantial. On pulse 002 in the ordinary split, even a hindsight
shift within 5% leaves at least 1.0550 and 1.0266 NMSE respectively for
the two feedback graphs. Allowing up to 15% leaves feasible errors of
.0741 and .0984 respectively. This is evidence of a large phase error.
Neither successful alignment supplies a causal prediction of that phase.

The tests compare the bounds with analytic solutions, discrete enumeration
and continuous optimization on small irregular three-output paths. For two
free interior times we can enumerate all segment pairs. If their optimal
projections are in reverse order on the same segment, the constrained
minimum uses a common time on that segment, maximizing agreement with the
average of the two observations. This is an independent exact check in
real arithmetic. All 24 randomized paths at three resolutions enclosed
their continuous minima to the numerical test tolerance.

Raw numerical outputs and the dashboard can be reproduced with the
[follow-up commands](PHASE_C_GRAPH_FOLLOWUP.md). The event receipt is
`2dbf92fc9baba4945f19765d9552adbf560e795a17e7a06938bdde735ad489ef`
and the grouped receipt is
`d97b65d5d4d5f189a60af52577089f2c6d57cef8818d5770c29b981e7bafb5f1`.
