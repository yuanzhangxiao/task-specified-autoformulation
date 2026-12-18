# How much evidence supports a scientific specification?

December 17, 2026 · Research proposal · [Paired response experiment](PHASE_C_COMPENSATION_REHEARSAL.md)

**December 18 follow-up.** [Testing a scientific claim with the fitted ODE](PHASE_C_FITTED_SPECIFICATION_EVIDENCE.md) derives a conditional Bayes factor, checks it on simulated systems with known truth and applies it to locked training fits.

The cost of abstaining and the harm of a mistaken forecast concern what to **do** with a model. A scientist can ask a different question first. How probable is a particular scientific statement given the observations and what the scientist told us? This question needs a model of uncertainty. It can be answered without pricing an abstention.

## Separate three questions

1. Did the interpreter understand the text? A language audit or confirmation by the scientist can answer this. An experiment can show that a reading conflicts with observations, but cannot recover the writer's intent in general.
2. Does a proposed scientific property hold in the system? This is the Bayesian question below. An instruction such as "use only training data" remains a rule. It has no scientific truth probability.
3. Is a forecast good enough to use? Even a high posterior probability of a pathway does not specify a forecast tolerance. Keep the forecast assessment separate.

For example, distinguish "the input influences some target", "there exists an active path to the measured concentration", and "the input acts directly on its derivative". These are different hypotheses. Evaluate paths with active coefficients and a specified intervention, since a syntactic edge with zero effect is misleading. If the scientific claim is about a negligible effect, specify its experimental resolution. Equivalence of latent coordinates can prevent direct effects from being identifiable.

## A model for observations and fallible statements

Let X contain the experimental design and allowed supplied histories, M an equation structure, and θ its coefficients, latent initials and observation model. D denotes the observed training trajectories. Let H be the indicator that (M,θ) has the property in question. Let S be a scientist's assertion about it, including possible silence. Distinguish a missing claim from a negative one.

For an assertion obtained independently of the training measurements given H, a starting model is

$$
p(M,θ,S,D\mid X)=p(M,θ\mid X)\,q(S\mid H)\,p(D\mid M,θ,X).
$$

Here q is a statement error model. For a positive assertion its two likelihoods are sensitivity and false-positive probability. A language parser can be represented by a second conditional distribution over extracted claims given S. Do not multiply the evidence from paraphrases, repeated calls on one prompt or clauses that say the same thing. If S was derived from D, model the dependence or report data-only evidence. A fitted vector computed from S and D is also not an independent observation.

For proper priors within both classes, define the marginal likelihood

$$
Z_h = \sum_M\int p(D\mid M,θ,X)\,p(M,θ\mid H=h,X)\,dθ .
$$

Then Bayes' rule gives

$$
\frac{P(H=1\mid S,D,X)}{P(H=0\mid S,D,X)}
=\frac{P(H=1\mid X)}{P(H=0\mid X)}
\frac{q(S\mid 1)}{q(S\mid 0)}
\frac{Z_1}{Z_0}.
$$

The last ratio is the Bayes factor from the trajectories. Report it separately from the assertion's contribution. A prior that already incorporates the statement must omit its likelihood multiplier. If statement reliability is unknown, show how posterior odds change across defensible assumptions. With just one experiment and one assertion one cannot learn arbitrary reliability and model discrepancy jointly.

A directly relevant precedent models uncertain expert statements about edges in Bayesian networks ([Amirkhani et al.](https://cs.ru.nl/P.Lucas/BN/pami-hossein2017.pdf)). Comparing evidence for classes sharing a property has been developed for dynamic causal models ([Penny et al.](https://journals.plos.org/ploscompbiol/article?id=10.1371/journal.pcbi.1000709)). These ideas require adapting the likelihood and structure priors to our ODE setting. Persistent residuals make independent sample noise a risky default for densely sampled trajectories ([Lambert et al.](https://arxiv.org/abs/2210.01592)).

## What can be guaranteed in bounded search?

Suppose we have a finite declared model space with known prior masses fixed before looking at the outcomes. Count the same model only once across alternative encodings and explicitly apportion mass within each family. Let A and B be the evaluated joint masses of observations and statements with H true and false respectively. Suppose valid upper bounds on the unfinished masses are U₊ and U₋. For positive denominators,

$$
\frac{A}{A+B+U_-}\le P(H=1\mid S,D,X)
\le \frac{A+U_+}{A+B+U_+}.
$$

**Derivation.** The posterior is (A+x)/(A+B+x+y). It increases with x and decreases with y. The extrema over the rectangle of possible remaining masses are opposite corners. The same argument uses lower and upper mass bounds on the evaluated parts if the integrals carry numerical uncertainty. If no evaluated mass and both classes remain possible, report the full interval.

With a fixed Gaussian covariance Σ, a proof that every parameter in one branch has squared residual in the Σ⁻¹ metric at least b bounds its likelihood by the normalizing constant times exp(−b/2). Multiplying by the branch's prior mass and a bound on the statement likelihood gives a valid contribution to U. The best residual found by an optimizer generally gives an **upper** bound on the minimum error. Using it for b would reverse the guarantee. Exact exclusions have zero likelihood only under a compatible hard observation model. Under unbounded noise they need a likelihood bound.

A search can prioritize branches by the possible reduction of the interval per unit of work. That priority is a heuristic. The interval itself holds for any search order if the assumptions and bounds hold. Stop when the interval is narrow enough for the scientific question or when the budget expires. Report remaining uncertainty either way. This guarantee is conditional on the declared model space. Assign explicit prior mass to alternatives outside it or state this limitation. Generating more samples from one family cannot by itself increase that family's scientific credibility.

## First feasible test

* Use synthetic training tasks with known properties, paired positive and negative formulations and deliberately corrupted claims. Keep hard interface rules fixed. Create a separate diagnostic search permitting both truth values. The deployed constructor still enforces mandatory rules.
* Start with a small fixed family where a Gaussian prior on linear coefficients permits exact integration conditional on known rates. Check the bounds against exhaustive enumeration. Compare calibrated probabilities, log losses and reliability by property on independent simulations. Also test correlated noise and a missing model family.
* Compare the assertion alone, data alone and combined evidence. Reuse training-only contrasts for computation, without counting summaries again in the likelihood. Test sensitivity to parameter priors and an explicit discrepancy model even on noise-free simulated data.

The present T2 study does **not** estimate a probability. A single administered event with other changing signals, an adaptively selected model set and an uncalibrated likelihood do not warrant a numerical posterior. Its evidence supports a predictive repair. Several mechanisms can still explain it.
