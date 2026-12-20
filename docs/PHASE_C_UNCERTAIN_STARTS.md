# Measurement error at the start of a trajectory

[Current graph assessment](PHASE_C_GRAPH_CONDITIONAL.md) · [Controlled calculation](../scripts/start_uncertainty.py)

A sensor can be equally noisy at every time, including the first. The first
sample has a special role only because a forecast uses it to initialize the
model. The current probability calculation conditions on the starts and
the supplied forcing histories as if they were known. This is a modeling
choice. It is plausible when, for example, an experiment sets a known
initial state and records its prescribed input schedule exactly.

## Which quantities are independent?

Write \(x_j(t)\) for event \(j\)'s state and \(h_q(x_j(t))\) for its true
output \(q\). A simple sensor model is

\[
Y_{jqk}=h_q(x_j(t_k))+\epsilon_{jqk},\qquad
\epsilon_{jqk}\sim N(0,\sigma_{qk}^2).
\]

Conditional on the true trajectories and design, assume the errors are
mutually independent across measurements, events and channels. A positive
error now gives no information about the sign or size of the next one.
The trajectories can be highly correlated. Sensor drift, a shared offset
or a smoothed signal can create correlated errors even when marginal
standard deviations are known. Known scales alone do not specify a joint
distribution. The current Gaussian procedure uses fixed channel scales.

For a prescribed input, distinguish the command from the delivered signal.
If the model uses the command as its input and the recorded command is
exact, a difference between command and delivery can itself be modeled
as dynamics. If the model uses physical delivery but that measurement is
uncertain, give it an error model. An auxiliary measured by another sensor
does not automatically inherit the accuracy of the prescribed controls.

## A direct check of the false alarm probability

Consider the known, correct model \(\dot x=-kx\) with unknown fixed
\(x_0\), one initial measurement \(Y_0=x_0+\epsilon_0\) and \(n\) later
ones \(Y_i=g_i x_0+\epsilon_i\), where \(g_i=\exp(-kt_i)\). The future
SD is \(\sigma\) and the first SD is \(\sigma_0\). Initializing at
\(Y_0\) gives residuals \(r_i=\epsilon_i-g_i\epsilon_0\). Across repeated
experiments, including remeasurement of the start,

\[
\operatorname{Cov}(r_i,r_j)=
 \sigma^2\mathbf1_{i=j}+\sigma_0^2 g_i g_j .
\]

The mean residual statistic \(Z=\sum_i r_i/(\sigma\sqrt n)\) is exactly
normal with zero mean and variance

\[
 s^2=1+\frac{\sigma_0^2}{n\sigma^2}\left(\sum_i g_i\right)^2.
\]

So the two-sided test at nominal level \(\alpha\) that incorrectly ignores
the initial error has false alarm probability
\(2\Phi(-\Phi^{-1}(1-\alpha/2)/s)\). Dividing \(Z\) by \(s\) before
testing restores level \(\alpha\) under these assumptions. This is an
unconditional frequentist calculation over repeated sensor measurements.
It does not require a prior on \(x_0\), or estimate any coefficient from
the evaluation sample.

For \(k=0.05\), times \(1,\ldots,20\), and \(\alpha=0.05\), each row used
100,000 simulated experiments. The exact adjusted rate is 5% throughout.

| First SD / later SD | Ignored, exact | Ignored, simulated | Adjusted, simulated |
|---:|---:|---:|---:|
| 0 | 5.00% | 4.95% | 4.95% |
| 0.25 | 10.66% | 10.60% | 5.00% |
| 0.5 | 24.98% | 24.97% | 5.03% |
| 1 | 50.39% | 50.54% | 5.01% |
| 2 | 72.65% | 72.78% | 5.00% |

These are results for a particular statistic and experimental design.
They do not estimate the false positive rate of the graph assessment.

## A separate Bayesian calculation

Let \(X_0\) include any uncertain true initial quantities. A probability
model for \(X_0\) can come from a controlled preparation, repeated independent
start measurements or an explicitly declared population distribution
learned on the fitting sample. The specification determines whether starts
are shared. For a fitted model \(M,\theta\), first condition this distribution
on \(Y_0\), then predict the later data by

\[
p(Y_{1:n}\mid Y_0,u,M,\theta)=
\int p(Y_{1:n}\mid x_0,u,M,\theta)\,
     p(x_0\mid Y_0,u,M,\theta)\,dx_0 .
\]

For an independent scalar Gaussian prior \(N(m,P)\) and a direct
measurement with variance \(R\), the updated mean is
\(m+P(Y_0-m)/(P+R)\) and variance \(PR/(P+R)\) for \(P+R>0\).
If the mean rollout is affine \(b+H X_0\), and the conditional initial
law is \(N(m_0,L L^\top)\), the predictive covariance is
\(D+(HL)(HL)^\top\), with \(D\) the diagonal matrix of subsequent sensor
variances. The supplied calculation evaluates the corresponding Gaussian
log density without forming a large dense covariance matrix. The columns of
\(HL\) encode shared effects. A start shared by several trajectories must
share columns as well. The log determinant matters when comparing models.

Use model weights conditional on the start if the initial measurement
distribution varies across models. Alternatively use the joint likelihood
of the initial and later measurements once. Conditioning twice on the
same initial value would double count evidence. For nonlinear dynamics,
integration over initial states generally needs a separate numerical step.
Linearization would give an approximation requiring calibration. This
treatment of an uncertain state given measurements follows the standard
[Bayesian filtering approach of Särkkä and Svensson](https://assets.cambridge.org/97811089/26645/excerpt/9781108926645_excerpt.pdf).

## What should the exclusion algorithm do?

- **Same true preparation guaranteed.** Even if the common value is unknown
  and the two initial readings differ, equal forcing for a closed subsystem
  implies equal true outputs from that subsystem. The later differences can
  still be tested, provided the comparison respects the sensor law.
- **Separate noisy starts.** Equal recorded numbers alone cannot establish
  equal true starts. With no bound on sensitivity, a small unobserved initial
  difference could produce a large later separation. Withhold that equality
  claim.
- **Bounded uncertainty with bounded sensitivity.** If the initial estimation
  errors are at most \(b_1,b_2\) and all admissible output maps at time \(t\)
  are \(K_t\)-Lipschitz in the full initial state for the same forcing,
  the observed gap can be at most
  \(K_t(\|\widehat x_{01}-\widehat x_{02}\|+b_1+b_2)+d_1+d_2\),
  where \(d_i\) bound subsequent measurement errors. This follows directly
  from the triangle inequality. A candidate-specific \(K_t\) cannot exclude
  a larger family without a uniform bound. A Gaussian SD is not a hard bound.

These checks are distinct from permitting freely fitted event-specific
initials. No future measurement is used to initialize a forecast. Existing
benchmarks, model choices and statistical thresholds are unchanged.
The example is separate from the production assessment.

~~~bash
PYTHONPATH=src:. python -m scripts.start_uncertainty --root output/start-uncertainty-20261220
~~~

## When can a noisy start conceal a mechanism?

The [conditional comparison](../scripts/initial_evidence.py) connects the
initial distribution to the existing [Bayesian design procedure](PHASE_C_GRAPH_DESIGN_RISK.md).
Consider two fixed candidate models predicting conditional means \(f_0\)
and \(f_1\) for the same vector of subsequent observations. Assume the
Gaussian predictive covariance is the same for both candidates,

\[
 C=D+BB^\top,\qquad D=\operatorname{diag}(\sigma_i^2),\quad \sigma_i>0 .
\]

For an affine rollout \(B=HL\) propagates the initial error after the
starting readings have been used. The columns can also represent other
known shared uncertainties. For example, if a vector of uncertain
delivered inputs acts through a linear map \(G\) and has conditional
covariance \(QQ^\top\) independent of the starting uncertainty, append
\(GQ\) as additional columns. A joint covariance factor is needed for
dependent quantities. This construction assumes a specified law for the
actual input given the recorded one. It cannot infer that law from
a command trace.

### A measure of ambiguity specific to two models

Write \(h=f_1-f_0\). Standardize by the future measurement SDs and set
\(w=D^{-1/2}h\) and \(A=D^{-1/2}B\). With \(A=U\operatorname{diag}(s)V^\top\)
a thin singular value decomposition, the squared separation is

\[
 d^2=h^\top C^{-1}h
   =\|w\|^2-\sum_j\frac{s_j^2}{1+s_j^2}(u_j^\top w)^2 .
\]

This follows by splitting \(w\) along the left singular vectors and their
orthogonal complement. The matrix \(I+AA^\top\) has eigenvalues
\(1+s_j^2\) on those directions and 1 on the complement. With fixed
means, extra uncertainty can only reduce separation. It has **no effect**
exactly when \(A^\top w=0\). In the rank-one case the fractional loss is

\[
 \frac{\|w\|^2-d^2}{\|w\|^2}
 =\frac{s^2}{1+s^2}\cos^2\theta,\qquad w\ne0,
\]

where \(\theta\) is the angle between the predicted mechanism difference
and the propagated start error after standardization. Even an uncertain
start may be harmless when the two shapes differ. If they align, an
apparent mechanism can look like an initial condition.

**Link to the posterior odds.** Subtracting the two quadratic log densities
gives \(\log {\rm BF}_{10} = h^\top C^{-1}(Y-(f_1+f_0)/2)\). Add this to
the log prior odds conditional on the start. Under model 1 this term has
mean \(d^2/2\) and variance \(d^2\). Under model 0 its mean is
\(-d^2/2\) with the same variance. Equal prior weights yield minimum
binary error \(\Phi(-d/2)\). For a predeclared direction, a likelihood-ratio
test of the simple model 0 against model 1 at level \(\alpha\) has
power \(\Phi(d+\Phi^{-1}(\alpha))\) for \(d>0\). At zero separation the
models are indistinguishable and only a randomized test can attain the
nominal power at that level.

The implementation applies a common transformation to means and
observations. Divide by the measurement SDs, then multiply each
\(u_j\) coordinate by \(1/\sqrt{1+s_j^2}\). The common density Jacobian
cancels in likelihood ratios. This recovers identity covariance and
allows [posterior probabilities](../scripts/graph_release/design.py)
and [expected Brier risk bounds](../scripts/graph_release/risk.py)
to be computed for a finite set of such models. With \(n\) measurements
and \(r\ll n\) uncertainty directions, the factorization takes
\(O(nr^2)\) work and uses \(O(nr)\) storage. Transforming each additional
forecast costs \(O(nr)\).

### Illustration with two controlled runs

The two candidate models share the known decay rate \(0.05\). One has no
input response. In the other, two prescribed pulses with opposite signs
produce mean changes \(\pm0.75\exp(-0.05(t-\tau))\) for \(t>\tau\).
The pulse occurs immediately after reading \(\tau=0\) or \(\tau=15\).
There are twenty later measurements per run. Each sensor SD is one
and the two initial readings are both zero.

For unknown starts the prior is centered Gaussian with SD 3. One common
start conditioned on both readings has variance \(9/19\). Separate
independent starts conditioned on one reading each have variance \(9/10\)
each. For a common start, propagation adds a multiple of \((g,g)\) to
the two trajectories, while the pulse moves them along \((h,-h)\).
The directions are orthogonal. For separate starts, perturbations along
\((g,0)\) and \((0,g)\) can imitate an early pulse. This example assumes
the common component propagates identically in the two runs.

| True starting condition | Separation at pulse 0 / 15 | Detection power at pulse 0 / 15 | Lower expected Brier risk |
|---|---:|---:|---|
| Known exactly | 3.041 / 2.052 | 91.9% / 65.8% | Earlier pulse |
| Common and uncertain | 3.041 / 2.052 | 91.9% / 65.8% | Earlier pulse |
| Separate and uncertain | 1.049 / 1.958 | 27.6% / 62.3% | Later pulse |

The specified rate for falsely selecting an effect is 5% for the
directional test. The Brier comparison uses equal prior weights.
With separate starts, the risk intervals were [0.19474, 0.19482] for the
earlier pulse and [0.11572, 0.11583] for the later one, rounded outward.
They do not overlap. The early pulse leaves more measurements after the
intervention. The later pulse leaves more measurements to resolve the
starting difference before the intervention. The preferable timing
depends on the observation design.

These numbers concern the two stated models. They do not certify absence
of a pathway across every possible equation. If different candidate
models propagate uncertainties differently, retain each log determinant
in `log_score`. A common transformation no longer suffices in general.
Tests of graph-implied equalities also need the appropriate transformed
null space or a separate argument. No graph elimination policy changes
on the basis of this illustration.

~~~bash
PYTHONPATH=src:. python -m scripts.initial_evidence --root output/start-uncertainty-20261220/design
~~~
