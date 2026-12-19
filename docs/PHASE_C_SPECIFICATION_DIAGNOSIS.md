# What failed when a model missed the data?

18 December 2026 · [Training-only report](../output/specification-diagnosis-20261218/study/REPORT.html) · [Previous joint probabilities](PHASE_C_JOINT_MECHANISMS.md)

A good forecast can come from a wrong explanation. A poor forecast can come from a good explanation with badly fitted coefficients. The first question is which explanations remain compatible with the measurements. The second is whether those measurements can distinguish the alternatives.

**Recommendation.** Use the procedure below to suggest a review, preserve rival models, or request more information. Keep the original requirements intact. An automatic change to a scientist's specification would require much stronger evidence about the coverage of the search. The most important counterexample below concerns a fast hidden response that looks instantaneous.

## Inputs and decisions

Before using assessment outcomes, fix a set of complete predictions $G$ and a subset $F$ representing the original equation family. Include variants both satisfying and violating the claims, in both the original and expanded families where possible. Fit them on separate training events. Each row includes the equations, coefficients, latent initial conditions or initialization rule, and observation model. Let $S$ be the rows satisfying **all** the typed claims, with the supplied polarity. An unspecified dependency is free. The procedure takes these labels as input. Whether the interpreter got a scientific statement right is a separate question.

1. Construct a single set $C$ of compatible rows. Two choices with different assumptions are given below.
2. Inspect $C \cap S$, $C \cap F$ and their intersection. Repeat for each individual clause. Record the indices of the surviving rows. An empty class **before** observing data means missing comparison support. Only an independent logical argument can make it a contradiction.
3. Inspect the closest pair with opposing labels. Report how hard it is to distinguish the pair and which question it affects. Poor information about one pathway need not block conclusions about a different one.

| Evidence within a covered comparison | Suggested response |
|---|---|
| No row survives | Check the expanded search, fitting, inputs and observation assumptions. Withhold attribution. |
| Only violating rows survive, including some original rows | Review the specification. A conjunction can fail without identifying a single offending clause. |
| Only added rows survive, including some compliant rows | Expand the equation family. Keep the specification provisionally. |
| Only added, violating rows survive | Review both. |
| A compliant expansion and a violating original survive, with no compliant original left | Either revision could work. Keep both explanations. |
| A compliant original and other explanations survive | Keep the alternatives and identify the most informative missing observation. |
| Only compliant originals survive | Retain them within this comparison. |

The same rules apply to positive or negative assertions and any number of observed outputs. An optimizer failure or a missing comparison is never a negative observation. If all available predictions come from one fitted point per structure, the conclusions refer only to those fixed forecasts. To exclude an entire continuous family requires coverage of its parameters and initial states, including possible loading of latent variables.

## A finite-sample guarantee

Suppose observations and all predictions have been transformed using the same known error covariance. Under candidate $j$, $Y=\mu_j+Z$ with $Z\sim N(0,I)$. The alternatives and this transformation must be independent of the assessment noise, conditionally on the fitting data and design.

For each candidate compute twice the best log likelihood gain over that candidate,

$$
T_j(Y)=\max_k\{2(Y-\mu_j)^\top d_{jk}-\|d_{jk}\|^2\},\qquad
d_{jk}=\mu_k-\mu_j.
$$

Generate $B=19{,}999$ independent standard normal vectors and replace $Y-\mu_j$ by each draw. The upper rank $(1+\#\{T_j^{(b)}\ge T_j\})/(B+1)$ is a valid Monte Carlo p-value by exchangeability, conservative at ties. This uses the [finite-simulation rank correction](https://arxiv.org/abs/1603.05766). We reject at 0.04.

Relative fit alone always leaves a winner. For an absolute check, project $Y-\mu_j$ onto the span of all forecast differences and onto its orthogonal complement. Each squared norm has a chi-square law with degrees of freedom equal to the dimension of the corresponding subspace. Use upper-tail tests and divide the remaining 0.01 equally between the nonempty subspaces. This detects both extrapolation beyond the candidates and a common unexplained residual. The split of the error budget is a design choice.

**Proposition.** If the true row is in $G$ and the error law holds, the probability of making any false exclusion of a true claim, conjunction, or family in this one assessment is at most 5%.

**Proof.** The probability that the true row fails any test is at most $0.04+0.01$ by the union bound. Whenever it survives, every set containing it intersects $C$. Thus all exclusions made by projection are simultaneously safe on that event. No independence between clauses or multiplication of posterior odds is needed. The probability covers the observation and Monte Carlo draws. It is neither conditional on the chosen simulation seed nor a simultaneous claim over folds, repeated looks or adaptively selected families. It does not bound missed detections.

**Continuous parameter cells.** If every prediction in cell $j$ is within whitened radius $r_j$ of its representative, subtract $2r_j\|d_{jk}\|$ inside the observed maximum while keeping the same simulated null. Cauchy–Schwarz bounds the resulting statistic by the centered one under every point in the cell. Replace each observed projection norm $v$ by $\max(0,v-r_j)$ before squaring. The triangle inequality gives the same coverage. Labels must be constant on a cell or every possible label must be retained. We demonstrate this for one affine coefficient. A fitted starting point and a second optimizer run provide no such bound.

For $m$ candidates, $n$ observations and $B$ draws, the direct implementation costs $O(Bm^2 n + mB\log B + mn\min(m,n))$ for one observation vector. It reuses null draws and computes one candidate at a time. The largest work arrays scale as $O(B(n+m)+m^2+mn)$. Additional systems under the same design share calibration. The guarantee is about exclusions. It gives no optimality claim for a choice of search vocabulary or computational budget.

## What counts as insufficient data?

If two opposite claims have identical predictions under identical noise, no test can distinguish that pair on this design. With known whitened Gaussian errors and distance $d$, the most powerful simple test at false alarm rate $a$ has power

$$
\Phi(d+\Phi^{-1}(a)).
$$

Project onto the line connecting the two means. Its coordinate has unit variance and changes mean by $d$. Thresholding it is optimal by the [Neyman–Pearson lemma](https://web.stanford.edu/~lmackey/stats300a/doc/stats300a-fall15-lecture13.pdf). Any uniform promise over a larger model class must hold for this pair. Consequently, at 5% size, a pair closer than 2.486 in whitened units rules out 80% uniform power. A larger distance alone gives no guarantee for the composite comparison.

We report this upper bound for the hardest pair across the original candidate list. We also find the nearest pair among surviving opposing answers. If only one answer survives, we compare those survivors with the opposing candidates from before screening. Each identified pair is a witness against a uniform power claim. This is **not** a conditional probability after selection.

We explored a cautious policy of deferring a challenge when this latter bound is below 80%. This policy is a sensitivity study developed after seeing the first controls. The statistical exclusion remains recorded. With inconclusive observations and no information bound we keep the question unresolved. With exact equality we seek a new intervention or sampling schedule. Repetition of an identical, uninformative design cannot help.

## Known-answer tests

Use the [previous 6,000 hidden-state systems](PHASE_C_JOINT_MECHANISMS.md) and the same first two noise draws. The two primary statements assert presence or absence of an immediate term and a memory term. Each is flipped independently with probability 0.2. The original equations use a linear drive. The expanded equations also allow saturation. We intentionally keep the shape of the drive out of the two statements so that all four combinations of correct or incorrect specification and adequate or inadequate family are possible.

| Design | True row retained | Wrong specification flagged | Correct specification flagged | Missing family detected | Adequate family flagged |
|---|---:|---:|---:|---:|---:|
| Pulse of height 1 | 5,746 / 6,000 | 1,498 / 2,079 | 72 / 3,921 | 0 / 1,481 | 0 / 4,519 |
| Heights 1 and 3 | 5,723 / 6,000 | 1,965 / 2,079 | 84 / 3,921 | 771 / 1,481 | 144 / 4,519 |
| Four independent repetitions of both | 5,894 / 6,000 | 2,062 / 2,079 | 1 / 3,921 | 1,451 / 1,481 | 18 / 4,519 |

At height 1 the two drives agree exactly. With two heights the hardest pair caps uniform family detection at 54.9%. With four repetitions the bound rises to 97.1%. The table measures average detection under the sampled population, which can exceed a worst-case bound. With both heights, 95 systems could be repaired in either direction and 46 had no survivors. Of the 499 systems with both problems, 253 triggered both exclusions.

**Cost of caution.** On the two-pulse experiment, the 80% policy left specification flags unchanged. It reduced false family warnings from 144 to 130, while detection fell from 771 to 439. We would keep the power bound as a reported diagnostic. The experiment gives little reason to adopt this particular veto as an automatic rule.

Adding the third assertion about saturation, as in the earlier experiment, leaves 729 statements denying memory while requiring saturating memory. Those are logically inconsistent by definition. Of the remaining 2,121 wrong specifications, 1,918 were flagged by the two-pulse comparison, with 90 flags among 3,150 correct specifications. The known-answer results measure this controlled family only.

### A correct specification can look wrong

Let the true response have memory only, $\dot x=60(u-x)$, $y=x+\epsilon$. The initial candidates allow rates 0.5 and 1.5 and a direct response. With the switch samples present, all 6,000 runs reject this entire limited set. Drop only the measurements at the two switches of each pulse and the limited search now challenges the correct specification in **5,951 / 6,000** runs. The changes happen between samples.

Adding the fast time scale to all active-memory templates reduces these challenges to **233 / 6,000**. Both answers survive 5,719 times. The true fast response and a pure direct effect have distance 0.01249 and maximum pairwise power 5.13%. The survivor-based veto misses the 233 mistakes. The full design analysis remains informative even when both members of a close pair have been discarded. This is a controlled expansion using the generating rate to test coverage. Automatic discovery of the missing rate remains open.

In a separate control with true gain 0.75, the two-point grid of 0.5 and 1 lost all its linear candidates to an apparent nonlinear alternative 224 times. Covering the interval from 0.5 to 0.75 by its exact maximum prediction displacement retained that cell in 5,996 runs. A grid exclusion is weak evidence against a mathematical family.

## Training-only replay without calibrated noise

We verified all 116 prior predictions on 13 omitted-training splits against masked replay. Three CSTR-hard fits remain diagnostic only. Seven splits had no selected fit and stay unassessed. No validation or test observations were used. The folds overlap and the analysis is retrospective.

For every rival we tried changing one output at a time to $(y+m)/2$, with $\dot m=(y-m)/\tau$, $m(0)=y(0)$, and $\tau$ one tenth of the event duration. The 188 probes are a common diagnostic change to the observation model. The mechanism labels still refer to the underlying equations. This is not evidence that any physical process has a lag. We did not refit the other coefficients.

Without a defensible error covariance, use the maximum over all omitted events and targets of post-initial RMSE divided by that target's fitting scale. For each tolerance $e$ keep all rows with error at most $e$. The analysis enumerates every breakpoint, including the initial empty interval. For a class $A$ the first possible tolerance is the smallest error among its members. This inversion is exact for these fixed predictions. No tolerance is selected from the assessment data and there is no 95% interpretation.

* The lag probe never lowered the best error on any of the 13 splits. That only tests this one extension.
* Seven of the 37 typed claim comparisons admit at least one pair giving identical sampled predictions. The reactor and basin claims concern ongoing input use. The physical balance requirements remain outside this test.
* On T2-easy, the four omitted training events were train_001, train_007, train_008 and train_014. The best error with the meal-to-glucose path was 0.13709536 and without it 0.13705371. Only the narrow interval between these values would compel a review of this path. No independent bound picks out that interval. The lowest error without any meal input was 0.30125732. Administered insulin and the supplied constant disposal term could each be removed with exactly unchanged predictions on these four events. None of these observations justifies changing the public specification.

## Follow-up

[Search coverage with protected refitting](PHASE_C_SEARCH_CERTIFICATE.md) derives the two error rates, compares posterior decisions with exclusion of entire parameter ranges and revisits the training forecasts with Orion’s recovery.

## Reproduce

The CLI runs just the controls when only the output root is supplied. The three optional archives enable the complete retrospective replay. Repeating the command verifies and resumes sealed stages. Use a new root after code or protocol changes.

~~~sh
root=output/specification-diagnosis-20261218/study
python -m scripts.run_specification_diagnosis --root "$root" \
  --joint output/joint-mechanism-evidence-20261218/verified \
  --revised output/compensation-rehearsal-20261217/verified \
  --source output/protected-rehearsal-20261217/rehearsal
python -m scripts.report_specification_diagnosis --root "$root"
~~~
