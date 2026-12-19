# Bounds for nonlinear fitting

18 December 2026 · [Training results and plots](../output/nonlinear-search-20261218/REPORT.html) · [Shared coefficients and Bayesian assessment](PHASE_C_SHARED_RESPONSE_BOUNDS.md) · [Previous affine tests](PHASE_C_FIT_SKIPS.md)

## What decision is protected?

For a **fixed training objective**, an allowed parameter region $Q$ and a fixed family, let
$F_Q=\inf_{\theta\in Q} f(\theta)$. Obtain $L_Q\le F_Q$ without solving the full optimization problem. A previously evaluated **feasible** fit of loss $U$ gives an upper bound on the best loss in the competition it belongs to. The following decisions use different thresholds.

1. To keep all possible winners, skip a region only when $L_Q>U$. Retain ties. If one representative per mechanism is wanted, use a separate feasible incumbent in each group.
2. To certify a fit, cover the whole parameter domain by regions. With $L=\min_Q L_Q$, $0\le U-F_{\rm best}\le U-L$. Stop at a predeclared tolerance or report the actual gap when the work budget ends.
3. To rule out adequate fits, every region must have $L_Q$ greater than the adequacy threshold. A loose bound or a failed optimization leaves the question open.

These are deterministic statements about a loss. A loss bound can also upper bound uncomputed Bayesian evidence if the likelihood and prior are specified. For example, if $f$ is the sum of squared **whitened** errors and the Gaussian normalizing constant $C$ is shared, the evidence from a region of prior mass $w_Q$ is at most $Cw_Q\exp(-L_Q/2)$. The NMSE in this experiment is not that likelihood. A losing family may still matter to posterior odds.

## A. Continuous parameters with a fitted gain

Use the RMS norm and its mean inner product. Let $b$ be the stacked target after subtracting a known reference. The remaining signal is $a g(\theta)$, where $a$ is an unrestricted shared coefficient and $g$ can be nonlinear. Each evaluation solves for $a$ analytically.

$$
f(\theta)=\min_{a\in\mathbb R}\|b-a g(\theta)\|^2,\qquad
a^*(\theta)=\frac{\langle b,g(\theta)\rangle}{\|g(\theta)\|^2}.
$$

At a zero feature take $a=0$. The theorem below needs **three computable bounds**, not a fit of the interior. For a cell with corner vectors $g_i$, let $H=\sum_i w_i g_i$ be the multilinear interpolant at a point, with nonnegative weights summing to one. Across the cell require

$$
\|g\|\ge m,\qquad \|g-H\|\le e,\qquad
\sum_i w_i \|g_i-H\|^2\le V.
$$

One can always take $V$ to be one quarter of the mean squared coordinatewise corner range. This follows by bounding the weighted variance of each coordinate by its squared range divided by four.

**Proposition.** Write $B=\|b\|$, $C_*=\min_i f(\theta_i)$, $G=B/m$, and $[v]_+=\max(0,v)$. For $m>0$, two computable lower bounds are

$$
L_1=\left[\sqrt{[C_*-G^2V]_+}-G e\right]_+^2,
$$
$$
L_2=B^2-\left(\sqrt{[B^2-C_*]_+}
\sqrt{(1+e/m)^2+V/m^2}+B e/m\right)^2.
$$

Set $L_Q=\max(0,L_1,L_2)$. If $m=0$, use zero. Provided $m>0$,

$$
0\le F_Q-L_Q\le C_*-L_Q\le G^2V+2BG e .
$$

**Proof.** Cauchy–Schwarz gives $|a^*|\le G$. At that same gain the identity

$$
\|b-a^*H\|^2=\sum_i w_i\|b-a^*g_i\|^2-(a^*)^2\sum_i w_i\|g_i-H\|^2
$$

gives a lower bound $C_*-G^2 V$. Use the reverse triangle inequality for the interpolation error to obtain $L_1$. For $L_2$, orthogonal projection gives
$|\langle b,g_i\rangle|\le\sqrt{B^2-C_*}\|g_i\|$ at every corner. Also
$\sum w_i\|g_i\|\le\sqrt{\|H\|^2+V}\le\sqrt{(\|g\|+e)^2+V}$.
Bound $|\langle b,g\rangle|$ by the weighted corner terms plus $B e$, divide by $\|g\|$ and use $f=B^2-\langle b,g\rangle^2/\|g\|^2$. The gap follows from $C_*\le B^2$ and the expression for $L_1$.

**Tightness in real arithmetic.** For a twice continuously differentiable feature on a compact domain with a uniformly positive norm bound, maximum cell width $h$ gives $V=O(h^2)$ and $e=O(h^2)$. Thus the bound approaches the best cell loss with absolute error $O(h^2)$. Halving the width quarters the asymptotic error envelope. This does not predict a factor of four in every observed gap. In $d$ nonlinear dimensions a uniform dyadic cover suffices with $O(\epsilon^{-d/2})$ cells at fixed $d$, including $O(1/\epsilon)$ here. Each cell has $2^d$ vertices and sample cost linear in the number of observations for the example below. The constants depend on feature size and derivatives. There is no dimension-free speed guarantee.

### Instantiation without benchmark semantics

For each varying supplied time series (input or auxiliary) and each varying observed target, use all training trajectories. Normalize time since the start by the longest duration, and normalize the driver to $[0,1]$ with its pooled training minimum and range. Use piecewise-linear interpolation. Subtract each target's observed initial value and divide by its pooled training standard deviation $s$ to get $b$. Score post-initial samples. The scalar comparison assumes equal sample counts per event. This tests the same family even for pairs with no scientific justification.

$$
\dot z=r(x-z),\quad z(0)=0,\quad g=\frac{z}{K+z},\quad
\hat y_j=y_j(0)+s a g_j .
$$

Equivalently, the response solves the nonlinear equation
$\dot g=r(1-g)[x(1-g)/K-g]$, $g(0)=0$. Both $r$ and $K$ are fitted continuously. The common experimental domain is $1/4\le r\le128$, $1/64\le K\le4$. The gain has no box restriction. These ranges and the tolerance are design choices. The proof is for this domain. The solver integrates the linear memory exactly in real arithmetic for the piecewise-linear input, including on irregular grids.

**How the three bounds are computed.** For the derivation take natural logs $p=\ln r$, $q=\ln K$. The implementation uses base-two coordinates and converts widths. For a fixed time, extend $x$ by zero before the event. Then
$z_r(t)=\int_0^\infty r e^{-ra} x(t-a)\,da$.
Twice differentiating in $p$ multiplies the kernel by $P(v)=1-3v+v^2$, $v=ra$.

* Under the unit exponential density, $E P=0$ and $E P^2=5$. Center $x$ at $1/2$ to obtain $|z_{pp}|\le\sqrt5/2$.
* Also $|P(v)|e^{-v/2}\le1$ for $v\ge0$, by checking zero and the two stationary points $(7\pm\sqrt{21})/2$ of the signed product. On $[r_l,r_h]$ with $\rho=r_h/r_l$, dominate the derivative kernel by $2\rho$ times the kernel at $r_l/2$. Thus $|z_{pp}|\le2\rho z_{r_l/2}$.

Write $a_0,c_0$ for the elementwise minimum and maximum of $z_l,z_h$ at the endpoint rates. The linear interpolation error for $z$ is at most
$D=(\Delta p)^2\min(\sqrt5/2,2\rho z_{r_l/2})/8$.
Kernel comparison and this interpolation bound give

$$
z_-=\max(a_0-D,z_h/\rho)\le z_r\le\min(c_0+D,\rho z_l,1)=z_+ .
$$

Then $m=\|z_-/(K_h+z_-)\|$. Take $V$ from the corner ranges above. At each endpoint $K$ the error of interpolation along $p$ is at most

$$
E_K=\frac{K D}{(K+z_-)^2}+\frac{K(c_0-a_0)^2}{4(K+z_-)^3}.
$$

The first term propagates the error in $z$ by the maximum slope of the saturation. The second bounds the error of interpolating the saturation between two values of $z$ by its maximum absolute second derivative times the squared range divided by eight. At fixed $z$, $|g_{qq}|=|g(1-g)(1-2g)|\le\min(1/(6\sqrt3),z_+/(K_l+z_+))$. Combine the two directions by convexity of the interpolation weights to get

$$
e=\left\|\max(E_{K_l},E_{K_h})+
\frac{(\Delta q)^2}{8}\min\left(\frac{1}{6\sqrt3},\frac{z_+}{K_l+z_+}\right)\right\|.
$$

No numerical derivatives or fitted interior coefficients enter this certificate. Other nonlinear features can reuse the proposition if their own three bounds are supplied.

### Search

1. Cache corner fits and the three needed memory trajectories per rate interval.
2. Keep the best feasible loss and the smallest lower bound among active regions.
3. Split the region with the lowest lower bound in half along both coordinates. Each child inherits at least its parent's bound.
4. Stop with the achieved gap at tolerance 0.001 or the budget of 16,385 region evaluations. A budget exit with a larger gap remains unresolved.

For the separate exact-grid comparison we initialize the screened traversal on a coarse subgrid, discard rectangles only on strict dominance and enumerate the remaining small tiles. Each exhaustive comparison uses independent caches. The verification pass checks every skipped rectangle against the minimum exhaustive score in that rectangle, every recomputed loss and the winning location, gain and loss. The grid experiment protects the exact gridded choice. The continuous experiment bounds what could be gained between points.

## B. Joint nonlinear systems

For a more general alternative, the interval implementation lifts the restricted equation compiler's scalar operations to interval operations. Its inputs are an equation graph, parameter intervals, initialization rules, known forcings, event times, observed training outputs, positive target scales and RK4 substeps. It uses neither benchmark identifiers nor a list of expected pathways. The archive adapter verifies dataset and solver identities separately. Supported operations include products, squaring, guarded division, absolute value, minimum and maximum, sine, square root, exponential, logarithm and hyperbolic tangent. The compiler also expands some composite functions, including sigmoids. Shared, observed and mapped initializers are supported. Unsupported operations and initialization scopes reject the calculation.

For an event $j$, output $k$ and post-initial sample $t$, let $I_{jkt}(Q)$ be an interval containing every possible **discrete forecast**. Let $d$ denote the distance from the observation to this interval divided by its fixed target scale and let $w$ be the interval width divided by the same scale. Let $\mathcal A$ average over time within each event and output, then equally over events and outputs.

**Proposition.** For a region with at least one feasible point,

$$
L_Q=\mathcal A(d^2)\le F_Q\le L_Q+\mathcal A(2dw+w^2).
$$

**Proof.** Each elementary rule encloses its output for all inputs in its argument intervals. Induct over the initializer, the four RK stages, the time steps and the algebraic observation map. Every standardized absolute residual lies between $d$ and $d+w$. Squaring and averaging establishes the result. An unsafe domain, unbounded intermediate result or unevaluated tail gives an unrestricted interval, contributing zero to the lower bound with the original denominator. The upper error estimate may then be infinite.

For a fixed finite computation with regular operations on a compact domain separated from singularities and discontinuous branch boundaries, natural interval widths tend to zero as all parameter widths vanish, until reaching numerical precision limits. For Lipschitz interval extensions the gap is at most first order in the input width. The constant can grow rapidly with integration length. Correlations between the same parameter at different times are lost. This explains why a bounded calculation may still be useless in practice. There is no claim of quadratic convergence for this case or of a guarantee for the exact ODE solution between RK4 steps. A certified bound for a different integrator would need a separate error enclosure.

## Training experiments

All inputs were from training splits. No held-out scores were read for selection. The mathematical inequalities use real arithmetic. Both implementations add conservative numerical margins and check independent calculations. Neither supplies a formal machine-rounding proof.

### Paired search across all public Phase C tasks

All 28 releases contributed. The 124 varying driver–target combinations gave 50 distinct numerical objectives after hashing the normalized time, driver and response arrays. Renamed and overlapping cases are not independent scientific replicates. Each problem was run with and without screening on each grid, twice in opposite orders using fresh caches. Timings are totals after averaging the two orders, including screening and excluding the independent audit. One gain fit means a scalar least-squares evaluation at a rate and saturation pair.

| Grid | Exhaustive gain fits | Skipped | CPU seconds, full → screened | CPU ratio, full / screened | Faster cases |
|---|---:|---:|---:|---:|---:|
| 65 × 65 | 211,250 | 6.6% | 1.70 → 1.94 | 0.88 | 8/50 |
| 129 × 129 | 832,050 | 59.0% | 6.25 → 3.91 | 1.60 | 44/50 |
| 257 × 257 | 3,302,450 | 86.0% | 24.28 → 5.90 | 4.12 | 49/50 |

Every gridded answer agreed exactly. At low resolution computing bounds cost more than it saved. CPU times are machine-dependent. This is a comparison against exhaustive grid search for the specified nonlinear response.

The continuous search used 84,103 profiles and 6.63 CPU seconds. It achieved an absolute gap below 0.001 NMSE on 50/50 problems. The actual feasible losses ranged from about 0.22 to 2.74. Tight optimization bounds can coexist with poor equations. An independent synthetic test with opposite residuals for duplicate events has known optimum 0.04 at an off-grid parameter pair. The continuous interval included that optimum and reached the same tolerance.

A single L-BFGS-B start from the log midpoint took 0.127 CPU seconds and 1,815 profiles. All 50 local fits were within 0.001 of the global minimum **as verified afterwards** using the independent lower bounds. Thus local fitting was the cheapest way to find a good parameter vector on this panel. We found no measurable need for exhaustive search just to find such fits.

For each target with competing drivers, keep the best local score as a fixed threshold. In the saved refinement trace of each competitor, stop at the first recorded lower bound strictly above that threshold plus a numerical guard. Otherwise continue to the original stopping point. All 21 distinct sets of numerical competitors separated a single winning response, excluding 44 of 65 entries. The replay required 72,381 instead of 138,469 region evaluations (47.7% fewer). These counts charge each competition independently, so shared members can count more than once. This is a retrospective operation count. No extra timing speedup is claimed. Several driver names can still describe the same response. The test cannot distinguish causal explanations or rule out combinations of drivers.

### Full nonlinear training fits

The historical protected fitting archive contains 204 variants in 13 of 20 folds, with 2–32 free parameters. Seven other folds abstained. **All active coefficients had unbounded search domains.** For a separate conditional study, center each free parameter at its starting value $p$ with radius $\rho\max(|p|,0.01)$ in the optimizer's units. Hold fixed parameters fixed. On each local box, enclose the entire scoring horizon. Split the box with the smallest lower bound along its widest relative dimension three times, evaluating at most seven boxes in total. Compare against the lowest available starting loss within that fold. The starts are available before recovery.

| Radius | Retained fits in box | Any unbounded samples | Positive lower bound | Tighter after splitting | Additional boxes excluded |
|---|---:|---:|---:|---:|---:|
| 1 | 201 | 156 | 13 | 11 | 11 |
| 0.25 | 197 | 124 | 55 | 53 | 12 |
| 0.01 | 188 | 108 | 172 | 97 | 12 |

The rows overlap. All additional local exclusions occurred in basin fits. Even the narrowest boxes lost information on part of every T2 rollout. No successful point rollout escaped the enclosures in 1,327 independent solver evaluations, including starts, distinct retained solutions in the box and interior probes. Seventy-two extra probes failed numerically at the largest radius. They provide no evidence of exclusion. The older unrestricted bounds still exclude 56 of 204 from competing for best training loss. **Zero additional unrestricted skips** are justified by these local boxes. The true optimizer may leave them. We did not run an accelerated production refit or change model selection.

## Recommendation

Use inexpensive local fits first. Ask for bounds when a fit might change a choice, when exclusion needs evidence, or when precision must be guaranteed. Retain a region whenever the calculation is unsupported, too loose, or has unresolved numerical validity. In particular, a lower bound derived for frozen upstream inputs is inapplicable when those inputs are refitted jointly. Before enabling whole-fit pruning, either cover the full admissible domain or derive a separate proof for the remaining tails. Preserve mechanism-specific comparisons and refitting safeguards.

## Reproduction

Run from the project checkout in the project Python environment. The first command uses public training data alone. The second also requires the historical protected fitting archives. The recorded joint replay pins the historical source tree at `b4a30367`. The analysis code is run from this checkout. Each experiment seals its plan and writes per-case checkpoints. Repeating the same command resumes without repeating measured trials. Use a new destination for fresh timing.

```bash
export PYTHONPATH="$PWD/src:$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
home_out="$PWD/output/nonlinear-search-20261218"
python -m scripts.run_nonlinear_search --root "$home_out/transfer"

snapshot="$home_out/versions/b4a30367"
mkdir -p "$snapshot"
git archive b4a30367 src/autoformalism scripts | tar -xf - -C "$snapshot"
PYTHONPATH="$snapshot/src:$snapshot:$PWD" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 \
python -m scripts.run_nonlinear_boxes --root "$home_out/joint" --workers 4 \
  --archive output/specification-search-20261218 \
  --source output/protected-rehearsal-20261217/rehearsal \
  --orion output/orion-matched-20261218/fit \
  --previous output/compensation-rehearsal-20261217/verified
python -m scripts.report_nonlinear_search --root "$home_out"
```

Both completed runs reproduced their sealed result hashes on resume. Training-only results are in `transfer/results.json` and `joint/results.json`. Timing records are separate. The portable `REPORT.html` includes per-problem details.
