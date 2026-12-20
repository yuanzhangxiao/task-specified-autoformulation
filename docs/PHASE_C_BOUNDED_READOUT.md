# What can a fitted output equation do, regardless of its hidden states?

## A check and a repair

Consider a scalar output with a fixed observed start, nonnegative leak \(d\) and
a source \(s(t)\) for which we know bounds,

\[
\dot y=s(t)-d y,\qquad B-A\le s(t)\le B+A.
\]

The two current oscillators have \(s=B+A\tanh q\). The function \(q\) can
depend on several hidden variables. An observed interval from \(t_i\) to \(t_j\)
forces the noiseless measurements to satisfy

\[
 |y_j-a_{ij}y_i - B g_{ij}|\le A g_{ij},\qquad
 a_{ij}=\exp(-d(t_j-t_i)),\quad
 g_{ij}=(1-a_{ij})/d .
\]

At zero leak use \(g_{ij}=t_j-t_i\). This follows by integrating the
differential equation exactly. It requires neither differencing a hidden
state nor averaging the forcing as if the kernel were flat.

**Proposition.** With the start fixed, the smallest possible worst absolute
sample error over all bounded measurable sources equals

\[
r_*=\max_{i<j}
\frac{\big[|y_j-a_{ij}y_i -B g_{ij}|-A g_{ij}\big]_+}
{1+a_{ij}{\bf1}\{i>0\}}.
\]

Take the maximum over events with their own grids. The result is exact for
the relaxation and gives a lower bound for any particular hidden dynamics.

*Proof.* A feasible rollout is within \(r\) of every measurement and has
zero initial error. The triangle inequality implies all the displayed pair
constraints. Conversely, let \(I_j\) be the permitted output interval at
time \(j\), with \(I_0=\{y_0\}\). The reachable interval at \(j\) is the
intersection of \(I_j\) and the image of the previous reachable interval
under \(x\mapsto a x+[B-A,B+A]g\). Every point of that image is attainable
with a constant source on the last interval. Until the first empty
intersection this recursion equals the intersection of all earlier
measurement intervals propagated to \(j\). Positive scaling and addition
of a common interval commute with intersection of overlapping intervals,
and exponential propagation composes. At the alleged first failure,
\(I_j\) meets each propagated interval by the pair constraints. Those
intervals also intersect one another because the preceding reachable
interval was nonempty. Pairwise intersecting real intervals have a common
point, a contradiction. Backtracking realizes a witness. \(\square\)

The bound and a worst pair take \(O(n^2)\) time and \(O(n)\) storage. For
a fixed candidate radius the recursion is linear. Bisection between zero
and a known attainable radius \(R\) costs \(O(n\log(R/\epsilon))\) to a
specified precision. The implementation checks the exact pair formula
against an independently constructed feasible curve, up to roundoff.

A positive radius excludes the **specific fitted** \(d,B,A\) at zero
noise. A radius below the allowed measurement error leaves feasibility
unresolved for the original ODE. It gives no posterior odds and no guarantee
of better forecasting. In particular, a saturating source at finite argument
may only approach an endpoint. For noisy data compare against an externally
justified tolerance. Do not use exact adjacent extrema as hard evidence there.

## Matched development test

The earlier failures and the bound on the two fitted families were known
when designing this experiment. The refit policies below were fixed before
looking at their omitted predictions. This is development evidence. All
decisions use only the corresponding public fitting complement. No input
schedule at issue time can change the chosen model.

1. Resume the original cubic and bounded feedback fits in each complement
   by verifying their sealed training receipts. Hold each model's leak fixed.
   It may differ across families when initial-value contrasts did not identify it.
2. At every nonlinear step, solve globally for \(B,A\) in the original
   rectangular bounds. For fixed hidden parameters the simulated output is
   affine in these coefficients, because the output does not feed back to
   the hidden equations. Search the unconstrained least-squares point and
   each edge of the feasible polygon, including vertices. Differentiate the
   profiled residual on the active face. Nonlinear fitting still has local optima.
3. Compare a two-by-two design with the same starts and 120 coarse plus 40
   fine function evaluations per arm. Early convergence is allowed.
   The first factor enforces the necessary source limits. With exact observations
   only adjacent intervals are needed. Intersect the original box with
   \(B-A\le\min s_i,\ B+A\ge\max s_i\), where
   \(s_i=d y_i+(y_{i+1}-y_i)/g_{i,i+1}\).
   The second factor adds the squared discrepancy in interval source,
   normalized by its event-weighted fitting variance, to level NMSE.
   Use the same interval operator on measurements and simulated outputs.
4. Report each family and the automatic choice within each arm. Choose by
   the previous training risk including small command changes and plateau
   excursions. Primary paired comparison is **envelope versus box**, using
   level loss alone. Report rate loss alone and the combination as controls.
   Failures are explicit. If either fit fails, that paired choice is unavailable.
5. Also show what ranking the **original** fits by the smallest worst bound
   would have done. It is a retrospective diagnostic proposed after seeing
   the original scores. It cannot change the locked primary forecast.
6. Seal all decisions and then all numerical forecasts before scoring.
   Compare mean, median, worst and paired changes on the four omission folds,
   with the full fit separate. Renamed forms are a reproducibility check.

Run from the repository using the same two public packet directories as the
[oscillator panel](PHASE_C_ORION_CYCLES.md), after its two underlying fits.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
R=output/readout-reproduction
.venv/bin/python -m scripts.bounded_readout fit --root "$R" --workers 2 \
  --cubic output/orion-stability-20261220/panel --cycle output/orion-cycles-20261220/panel "$P1" "$P2"
.venv/bin/python -m scripts.bounded_readout issue --root "$R" "$P1" "$P2"
.venv/bin/python -m scripts.bounded_readout score --root "$R" "$P1" "$P2"
```

## Matched results and numerical recovery

The initial computation reported six unresolved cycle refits per wording.
Four affected fold 0, including the matched control. The other two were
the source-loss arms on fold 1. Comparing only their available scores
would strongly favor the arms that lost the difficult fold. Those failure
receipts remain intact.

A separate resolution pass took the exact saved endpoint of **every** arm
and recomputed all training, input perturbation and activity checks. It
refined RK4 until every coordinate agreed on successive grids to within
\(10^{-5}\) normalized units, using up to 32 subdivisions per base step
on this panel. No coefficient changed. The maximum difference from DOP853
across all issued curves was \(4.05\times10^{-7}\) output SD. Both prompt
variants yielded identical statistics. All entries below use 16 omitted
events. The rightmost column uses the original training risk rule within
each row, applied after numerical verification.

| Objective and constraints | Cubic mean | Bounded cycle mean | Automatic mean | Automatic median | Worst |
|---|---:|---:|---:|---:|---:|
| Original fits | 0.71584 | 0.39611 | 0.69783 | 0.15516 | 3.67413 |
| Matched box refit | 0.70319 | **0.39213** | 0.71326 | 0.18616 | 3.67423 |
| Enforce source limits | 0.78277 | 0.39429 | 0.79505 | 0.31748 | 4.02781 |
| Add normalized source loss | 0.71443 | 0.41435 | 0.70731 | 0.14032 | 3.68831 |
| Enforce limits and add loss | 0.76418 | 0.39585 | 0.74445 | 0.27905 | 3.78629 |

Enforcing the inequalities removed the necessary contradiction at measured
starts and all later observations for the relaxed equations. On the paired
automatic comparison it improved only 3/16 events relative to the box
refit and increased mean NMSE by 0.08180. Forcing the interval extrema to
be attainable can make fitting the rest of the waveform harder. Within
the bounded cycle, the combined treatment reduced the worst error from
2.550 to 2.150 while increasing the mean slightly. Keep the bound for
diagnosis. This comparison does not justify a default hard constraint.

Ranking the original fits by the smallest worst bound alone would have
selected the cycle on all four complements, averaging 0.39611. It would have
chosen the cubic on the full data. That score is retrospective, and the
bound applies to a specific readout. A broad enough source range can give
a bound of zero even for an inaccurate inner oscillator.

```bash
.venv/bin/python -m scripts.readout_mesh --root "$NEW_ROOT" --source "$R" \
  --workers 2 "$P1" "$P2"
```

The decision, forecast and score hashes repeated on deterministic resume.
The supplemental scores have digest
`a14952f293e4899f7e080cae9f348ef7d4fdcd7d315f2c38125758b8cfa3157d`.
