# From fitted ODEs to statements about missing paths

19 December 2026 · [Release](PHASE_C_GRAPH_RELEASE.md) · [Graph search](PHASE_C_GRAPH_SEARCH.md) · [Risk and design](PHASE_C_GRAPH_DESIGN_RISK.md) · [Finite simulation](PHASE_C_GRAPH_RANK.md)

**Two different questions.** Among models with explicit forecasts, how much probability supports a scientific claim? Can the measurements rule out *all* models missing some route, even if none of our proposed equations is correct? The first answer depends on the available equations. The second uses a necessary equality implied by the absence of a path. A model that meets a path requirement can still give a poor forecast. A numerical refusal does not count as a scientific contradiction.

This note describes the outer procedure in [adjudicate.py](../scripts/graph_release/adjudicate.py). The [previous evidence note](PHASE_C_GRAPH_EVIDENCE.md) also studies sequential and profile rules. They are separate analyses. Only one rule registered before seeing the assessment responses contributes exclusions in the release.

## 1. The data and the role of the fitted model

Fix a public design with observed initial values, exogenous signals, covariates and declared auxiliaries. Require a causal graph with shared equations, no unrecorded independently varying initialization or event effects, and a unique solution over the interval. A deterministic initial map can vary with the measured start. The comparisons use aligned grids and compatible interpolation. An arbitrary hidden initial for each event would invalidate the equality unless the two hidden starts were known to coincide. Input measurement error requires its own treatment. Assume that all parts of the design being conditioned on can legitimately be fixed. In particular, a noisy response reused as a forcing signal can invalidate conditional independence.

For probabilistic assessment [split whole training events](../scripts/graph_release/assessment.py) by a fixed hash of the event identifier, then alternate into fitting events $A$ and assessment events $B$. Never split adjacent time points. Before using any post-start observation of $B$, [fit candidates on A](../scripts/graph_release/causal_assess.py). Relax the very path assertions to be tested. Keep the outputs, initialization conventions and available drivers. Include numerical challengers and persistence. Freeze the bank, coefficients and predicted means on the designs in $B$. A separate forecast fit uses all training outcomes. It supplies no fitted means for this assessment. The sample split is statistical, not an access control against a researcher who has already seen the data.

For every surviving pair $j=(M_j,\hat\theta_j)$, including its output map and initialization, write $f_j$ for its rollout divided by the known target-specific standard deviations. Stack all post-start measurements in the same order to get $Y$. Define
\[
  w_j\ \propto\ 2^{-c_j/2}, \qquad
  q_j(Y)=\phi_n(Y-f_j), \qquad
  r_j(Y)=\frac{w_jq_j(Y)}{\sum_i w_iq_i(Y)} .
\]
Here $c_j$ is the declared cost. Normalize the named weights to sum to one. This is a conditional distribution on fitted **point predictors**, with no implicit integration over unknown coefficients. Multiple starts or equivalent parameterizations can affect the weights if retained as separate candidates.

For a Boolean claim $S$, evaluate $h_j=\mathbf1\{G_j\models S\}$ once on each whole graph. The probability within this finite bank is $p_S=\sum_j r_jh_j$. With prior mass $\pi_S=\sum_j w_jh_j$ and both sides present,
\[
  \log BF_S=\operatorname{logit}(p_S)-\operatorname{logit}(\pi_S).
\]
This formula compares two conditional mixtures. A conjunction uses its own $h_j$ across the same bank. Multiplying posterior odds of correlated mechanisms is generally wrong. Reusing the forecast residuals as independent evidence would count the observations twice. This calculation conditions on the public claim under consideration. There is no assumed reliability model for the scientist's prose.

For sensitivity and testing add 10% predictive mass distributed equally across five spherical components centered at persistence with SD multipliers $1.25,2,4,8,16$. Write $q=\sum_j\pi_j N(f_j,s_j^2I)$ for this extended mixture. The new components have no scientific label. [Alias bounds](../scripts/graph_release/aliases.py) and the [reporting checks](PHASE_C_GRAPH_DESIGN_RISK.md) distinguish unsupported probabilities from two-sided comparisons. A local test can still find an impossible omission when the fitted bank has no candidate representing the necessary mechanism.

## 2. Which contrasts does a graph force to vanish?

Consider a finite inventory $F$ of possible transmissions into measured outputs, including paths, memory of a past input and initial dependencies. For $D\subseteq F$, let $H_D$ assert absence of **all** facts in $D$. The [contrast compiler](../scripts/graph_release/contrasts.py) determines which starts or signals differ before each time in each compatible pair of experiments. For an ongoing input difference it allows any directed route. A past difference needs memory. A differing start can reach the output through an initializer. Static differences can act both ways. Each comparison gives a set $C$ of possible distinguishing facts. When $C\subseteq D$ after logical implications, $H_D$ forces the same mean. This is a necessary condition. A listed path can have zero gain or be canceled.

**Deterministic case.** If the two measurements have absolute error at most $b$, a difference strictly greater than $2b$ contradicts their equality. At least one member of $C$ must hold, provided the assumptions hold. No error distribution, coefficient search or posterior is necessary. An empty $C$ challenges the observation and initialization assumptions themselves. This can be run on a new equation long before any trajectory fitting.

For a declared Gaussian law, [merge overlapping equalities](../scripts/graph_release/causal_assess.py) transitively. In whitened coordinates let $P_D$ denote projection onto vectors constant within each resulting group, including singletons. Let $R_D=I-P_D$ and $d=\operatorname{rank}R_D$. Under $H_D$ the population mean has $R_D\mu=0$. Write $X,V$ for orthonormal coordinates of $P_DY,R_DY$. After conditioning on the design and $A$, assume post-start errors are independent standard normals. Then $V\sim N(0,I_d)$ independently of $X$, whose mean is unrestricted. This counts an equality group of size $m$ as $m-1$ independent coordinates, even when more pairs were used to build it.

## 3. Likelihood ratios with nuisance levels

Denote the corresponding density in these coordinates by $q(x,v)$. Consider three evidence statistics
\[
 E_{\rm prof}=\frac{q(X,V)}{\phi_{n-d}(0)\phi_d(V)},\qquad
 E_{\rm cond}=\frac{q(V\mid X)}{\phi_d(V)},\qquad
 E_{\rm marg}=\frac{q_V(V)}{\phi_d(V)}.
\]
The release uses the third under the Gaussian contract. Each of the last two has conditional null expectation one for every common level. The first has expectation at most one. Conditional evidence is well defined here because the mixture is positive.

**Proposition 1.** Both alternatives dominate the profile statistic pointwise. The marginal statistic is invariant to an arbitrary common shift within each group. Under $q$, its expected log evidence is optimal among nonnegative functions of $V$ with null expectation at most one. The corresponding conditional optimum gains exactly $I_q(X\mathbin{,}V)$ nats in expected log evidence.

*Proof.* Every spherical component has $s_j\ge1$ and independent coordinates in the two subspaces. Hence both $q_X(X)$ and $q(X\mid V)$ are mixtures of densities bounded by $\phi_{n-d}(0)$. Divide the joint numerator by each to get the two comparisons. Common shifts leave $V$ unchanged. For a competitor $e$, normalize $e\phi_d$ to a density. Its expected log score loses the KL divergence to this density plus the negative log normalizer, both nonnegative. The zero function is trivial. Repeat at fixed $X$ for the conditional optimum. The difference is the expected log ratio of the conditional density to the marginal density. $\square$

This is the standard conditioning idea in [testing with nuisance parameters](https://stat210a.berkeley.edu/fall-2025/reader/testing-nuisance.html). The extra information in $X$ can hurt when the predicted levels are misspecified. A false precision about the baseline can concentrate the conditional mixture on a poor predictor of differences. The observed drift control below motivated the invariant statistic.

For computation let $C(z)=\sum_g[\sum_{i\in g}z_i^2-(\sum_{i\in g}z_i)^2/|g|]$. Then
\[
 E_{\rm marg}=\sum_j\pi_js_j^{-d}
 \exp\{[C(Y)-C(Y-f_j)/s_j^2]/2\}.
\]
There is no need to form a projection matrix. Work per distinct partition is $O(nJ)$ for $J$ components after constructing the groups. If $d=0$, the value is one. As a useful check, any single unit-scale forecast with projected mean $m$ and mixture mass $w$ gives the local power lower bound
\[
 \Pr_\mu(E_{\rm marg}>1/\alpha)\ \ge\
 \Phi\left(\frac{m^\top R_D\mu-\|m\|^2/2+\log(\alpha w)}{\|m\|}\right),\qquad m\ne0
\]
in common coordinates. This follows by retaining its one positive term. A forecast pointing in the wrong direction gives little guaranteed power. Validity uses only the null law even when every fitted equation is wrong.

## 4. Paired evidence under within-event correlation

Choose one method *before* using the assessment outcomes. The alternative in [power.py](../scripts/graph_release/power.py) uses only disjoint pairs of whole events. For a given $D$, project each pair onto coordinates forced equal by $H_D$. Use the unit direction of its prior mean predicted difference, ignoring pairs with no direction. Fix the matching using the predictive bank and the design alone. Assume **joint invariance under arbitrary sign flips of the paired difference vectors** conditional on this information. Independent events with exchangeable noise within each matched pair suffice. Repeated time points are never treated as independent signs.

Take the smallest $h$ with $2^{-h}\le\alpha$. At $\alpha=0.025$ this is six. Require all six signed projections to be positive. Insufficient pairs or zero votes cannot force a rejection. Under the null each orbit has at most one of its $2^h$ sign assignments in the rejection set. The size is at most $1/64$ for this setting. This is a special case of the [group-invariance principle](https://link.springer.com/article/10.1007/s11749-017-0571-1). The paired mode uses the declared marginal scales for normalization. It does not produce a Gaussian posterior.

**Matching objective.** Under a working independent Gaussian alternative, let $p_{je}=\Phi(d_e^\top m_{je})$ for the chosen unit direction and model $j$'s projected pair mean difference in units of $\sqrt2$ SD. For matching $L$, the working chance of six positive signs is $\sum_jw_j\prod_{e\in L}p_{je}$. Jensen gives a lower bound on its log equal to $\sum_{e\in L}\sum_jw_j\log p_{je}$. Maximize this additive bound after prioritizing cardinality. This is distinct from maximizing the probability itself.

For up to 14 events [subset dynamic programming](../scripts/graph_release/invariant.py) either skips the first unused event or pairs it with one remaining event. The state is the unused subset and remaining capacity. A direct implementation takes $O(hm^2 2^m)$ work for $m$ events and $O(h2^m)$ values plus solution storage. Larger designs use a descending greedy matching. Its half-weight bound applies to the nonnegative shifted edge weights. Charge each optimal edge to a picked edge that preempted it, at most two per pick. If the cap binds, charge any remaining, no heavier edges to spare slots among the picks. This gives **no** constant factor on power. Greedy can miss a matching of size six. The working power model affects efficiency. The sign proof requires only the stated invariance.

## 5. Simultaneous scientific claims and graph search

**Theorem 2.** At a single assessment using a fixed valid local test for each $D$, with probability at least $1-\alpha$, every reported necessary disjunction contains a true transmission. This includes disjunctions requested adaptively by the graph search. The true dynamical law need not belong to the fitted prediction bank.

*Proof.* Reject $H_D$ only if every $H_L$ for $L\supseteq D$ is locally rejected. Let $T$ be the set of all actually absent facts in the inventory. Every true intersection corresponds to $D\subseteq T$. Even one false rejection requires local rejection of $H_T$. Its probability is at most $\alpha$ by the Gaussian expectation bound and Markov's inequality, or by the paired argument. This is [closed testing](https://academic.oup.com/biomet/article-abstract/63/3/655/270960) applied to the graph. A rejected absence set implies the corresponding OR of transmissions. The result follows. $\square$

**What can change adaptively?** Scientists can ask which paths are necessary, whether a collection of bans is compatible, or what minimum number of transmissions remains possible, all against the same closed family. A new forecast roster built using $B$, switching the test after seeing $B$, or repeatedly checking a sequence of new datasets needs separate control. This is a per-packet error probability. It does not give 97.5% posterior confidence in a graph, cover an entire panel of packets, or ensure a fitted graph will predict accurately.

**Implementation.** Store maximal nonrejected absence sets. A query $D$ is still open when some stored set contains it. Otherwise repeatedly delete facts while preserving rejection to return an inclusion-minimal clause. For a subset $K$ of the inventory, $\min_L |K\setminus L|$ over those maximal sets is a simultaneous lower bound on the number of present facts in $K$. All these operations are deterministic once the family is fixed.

* The [conditional traversal](../scripts/graph_release/closure.py) has an interval bound. If $D$ grows, its common-level subspace shrinks. The log profile grows. The log density of projected group means with the unit Gaussian constant removed also grows because projecting away coordinates decreases the residual norm and all $s_j\ge1$. On the lattice interval $L\subseteq D\subseteq U$, subtract the second log score at $U$ from the first at $L$ to lower-bound log conditional evidence throughout.
* The [released traversal](../scripts/graph_release/invariant.py) allows nonmonotone local scores. Visit from the largest absence set. A local nonrejection blocks all its subsets. A budget stop retains every unopened branch. The full lattice can require $2^{|F|}$ queries. Identical partitions reuse one test. The registered limits are 2,048 intersections, 3,000,000 units of numerical verification and 4,096 review search nodes. These limits can reduce power.
* [Numerical assurance](../scripts/graph_release/certificate.py) checks every candidate exclusion. For Gaussian evidence it recomputes centered sums on the represented numbers as rationals and bounds the normalized prior weights using integer square roots. For exponent $x$, start below $1+x/2^k$ with $k\ge96$ large enough for positivity, square $k$ times with downward rounding, and multiply by a lower weight. This stays below $\exp x$. Discarding extremely negative terms or capping large ones only decreases the lower bound. Require a strict bound above 40. For the paired decision verify each selected signed dot product as a rational number. Inadequate floating-point resolution or work results in conservatism. Exact arithmetic on the stored numbers cannot fix a wrong observation model.
* [Review](../scripts/graph_release/specification.py) distinguishes an empty compatible family, a necessary disjunction contradicted by the user's bans, and retained compatible graphs. A disputed ban can produce explicit review-only graph alternatives. They are never silently promoted. Failure of a particular model to transmit a detected effect challenges that model. Failure to reject a ban leaves it open.

## 6. Performance with ground truth known only to the evaluator

[Initial protocol](PHASE_C_CONDITIONAL_PROTOCOL.md) · [Follow-up protocol](PHASE_C_INVARIANT_PROTOCOL.md) · [Allocation study](../scripts/graph_release/allocation_study.py). Each scenario uses 48 A-only fits and 1,000 B noise repetitions per fit. There are 432,000 simulated assessments in total. Comparisons reuse draws. The 48 fit groups, rather than the individual draws, supply standard errors. The controls test the mathematical score and closure in batches. The separately evaluated release also verifies proposed exclusions arithmetically.

The table shows the percentage of closed challenges to `u cannot affect y`. For a true prohibition this is a false challenge. The last two columns use the sign orbit ordered by joint likelihood and the six-pair working-power matching, respectively.

| Control | Profile | Conditional | Marginal | Sign orbit | Six signs |
|---|---:|---:|---:|---:|---:|
| True ban, independent errors | 0.000 | 0.000 | 0.006 | 0.790 | 1.325 |
| Small omitted effect | 0.000 | 26.717 | 27.723 | 36.142 | 38.848 |
| Moderate | 1.065 | 93.121 | 93.285 | 87.044 | 88.029 |
| Strong | 100 | 100 | 100 | 100 | 100 |
| Moderate with common drift | 0.000 | 0.000 | 93.285 | 87.044 | 88.029 |
| Identical drivers, true ban | 0.000 | 0.000 | 0.004 | 0.000 | 0.000 |
| Unmatched starts | 0.000 | 0.000 | 0.000 | 0.000 | 0.000 |
| Silent in A, active in B | 0.000 | 0.000 | 100 | 0.000 | 0.000 |
| True ban, AR(1) correlation 0.85 | 0.075 | 6.321 | **10.102** | 1.100 | **1.527** |

For the moderate effect the marginal and paired estimates had standard errors of 0.51 and 0.15 percentage points. The marginal check retained power under a shared offset and detected the unseen input through the broad reserve. The tabulated AR control violates the independent error model. Ordinary Gaussian evidence is unsafe there. Signs lose power without directions or enough pairs. Reallocating the signs raised support for the second required driver from 0% to 100% on the moderate control. None of these percentages constitutes the chance a new mechanism is true.

[Independent challenge](PHASE_C_ORION_SPECIFICATION_TRANSFER.md) on fresh systems produced 6 reviews of 14 false bans and zero reviews of 10 true ones. Four of nine false bans were challenged under the Gaussian rule and two of five under signs, on different cases. Eight false bans remained compatible. A [second challenge](PHASE_C_ORION_REPORT_TRANSFER.md) intentionally included observationally identical opposite truths. The policy challenged 2 of 16 false bans and 0 of 16 true ones. The controls explain the high simulated sensitivity. A new design can be far less informative. No official validation or test data were used.
