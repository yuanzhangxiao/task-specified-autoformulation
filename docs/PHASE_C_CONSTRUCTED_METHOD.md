# Testing a specification with automatically constructed dynamical models

[Results](PHASE_C_CONSTRUCTED_RESULTS.md) · [LaTeX algorithm](PHASE_C_CONSTRUCTED_ALGORITHM.tex) · [Reproduction and new problems](PHASE_C_CONSTRUCTED_REPLAY.md) · [Ordered decision theory](PHASE_C_ORDERED_THEORY.md) · [Source](../scripts/constructed_assessment)

## What is being inferred?

For a fixed external input $u$ and measured output $y$, ask which changes in the noise-free output are possible if the preparation and the other input histories are held fixed. Let $h_*$ denote the truth over the allowed interventions.

| Class | Meaning | Necessary equality |
|---|---|---|
| N | No effect of $u$ | Equal outputs for every matched pair at the same time |
| C | Some effect of $u$, entirely through its current value | Equal outputs when the current values of $u$ also match |
| H | Earlier values of $u$ can matter at equal current values | Equal outputs still required under identical complete histories |

These statements concern possible behavior. A model can have states that remember other inputs and still belong to C for this question. An observed state can store memory without any added hidden state. An absent path implies N under a shared preparation and unique dynamics. A dynamic path permits H but its coefficients can cancel. We use graph reachability to group hypotheses by **capacity**. Independent evaluation labels describe actual counterfactual behavior. Multiple internal graphs can have the same behavior.

A claim about an edge, an unobserved cause or an entire graph can only be challenged through a necessary implication of that claim. A restriction that still permits all three behaviors cannot be refuted by this test.

## Algorithm

**Inputs.** One query declared in advance, independent background constraints, measured starts, input schedules for two disjoint panels of whole experiments, outcomes on the first panel A, and a known observation law. Outcomes on the second panel B arrive only after a commitment. The implementation uses one real-valued output, exact held inputs, a shared exact preparation including hidden starts, common initial inputs and output, and independent Gaussian measurement errors with known standard deviation $\sigma>0$ after time zero. Schedules are exogenous. There is no fitted noise model or reuse of a noisy start as truth.

**Output.** A set of surviving behaviors, an explanation and proposed action for the queried requirement, a list of compatible fitted alternatives and a separate model compatibility diagnostic. Optional probabilities are explicitly conditional on the finite modeling choices. Any proposed specification change is advisory.

| Step | Operation | Information boundary |
|---|---|---|
| 1 | Remove the queried restriction from the search constraints. Keep independent requirements. Specify the meaning of the assertion separately. | Formal task, designs |
| 2 | Construct possible equation contributions. Reserve a current and a dynamic contribution for every input. Fill remaining slots by reductions of training residuals. | A |
| 3 | Enumerate permitted term sets, charging for shared states once. Check independent graph constraints, fit gains, classify paths and retain multiple rival models in each class. | A |
| 4 | Propagate each graph on the new input schedules. Record equations, gains, predictive distributions, comparison groups and the rule for ranking. Freeze before reading the new outcomes. | A and B inputs |
| 5 | Form independent contrasts for changes in current input and changes in past input. Use predictions from step 4 to rank the observed differences among reference differences. | B outcomes once forecasts are fixed |
| 6 | Apply the nested exclusions, translate the surviving set back to the original statement and record evidence. Separately update the model weights and check the fitted family. | No refit or choice of procedure on B |

The constructor takes arrays and a formal statement. Its only channel names are positions such as `x0` and `x1`, plus `y`. It receives no benchmark identity, family label, correct graph, preferred intervention, fitted parent or truth key. The challenge held the background unrestricted. A separate executable interface accepts independent formal constraints and refuses a background constraint on the queried input. The study compared multiple procedures side by side. Only the registered constructed ranking informs the standalone action.

### From inputs to candidate equations

Normalize time to $[0,1]$. Scale each input by its maximum absolute value on A, using one for a zero scale. Denote the resulting values by $v_i$. The portable vocabulary uses $1$, $v_i$, $v_i-v_i(0)$, $v_i^2$, $v_i/(1+|v_i|)$, $\sin(\pi v_i)$, $\tanh(2v_i)$ and $v_i v_j$ for $i\ne j$. With shared zero starts, remove redundant differences. Each drive $f$ can contribute to the output by

$$
D_f(t)=f(t)-f(0),\qquad
J_f(t)=\int_0^t f(s)\,ds,\qquad
\dot z_{rf}=r(f-z_{rf}),\qquad z_{rf}(0)=0,\quad r\in\{1,4,16\}.
$$

A constant or initial difference has no separate direct slot. A model adds a weighted sum of these columns to $y(0)$. Combining terms at one rate into a single state gives exactly the same output by linearity. At knot $j$, a direct term sees the new value. A state sees the preceding interval's levels up to that knot. Specifically,

$$
z_{j+1}=z_j+(1-e^{-r\Delta t_j})(f_j-z_j).
$$

We reserve a direct level and a rate-4 level for each input. For another column $f$, residualize it against the current training set of columns and score $(e^\top f_\perp)^2/\|f_\perp\|^2$ for training residual $e$. Interleave rankings from successive fits to nominate up to 16 terms. A linear contribution costs one, a nonlinear contribution costs two, and a distinct dynamic mode costs one extra. Enumerate up to three contributions, total cost seven, at most 12,000 expanded nodes. These are explicit search choices. A guarantee over the finite search cannot establish that the best real equation was nominated.

The [graph search](PHASE_C_GRAPH_SEARCH.md) enforces the independent hard rules, then checks for degeneracy, inactive contributions and simple cancellations. A graph has capacity N if it has no causal path from $u$ to $y$, H if it has a dynamic path and C otherwise. All predicted means and uncertainty directions are checked against the corresponding comparison equalities. Fit quality and whether a difference can be transmitted are recorded as diagnostics. Poor approximations can still be useful for ranking. Neither a failed training fit nor a missing graph class can, by itself, rule out a scientific hypothesis.

### From an equation to a probability law

Stack $a=(y_A-y_0)/\sigma$ after the start. A matrix $F$ contains the training responses to unit gains. Conditional on a model $M$, each physical gain has prior standard deviation $2\sigma$. Set $L_A=2F$ and write $a=L_A\beta+\epsilon$ with $\beta,\epsilon$ independent standard normal vectors of their respective dimensions. For a thin QR decomposition,

$$
\begin{bmatrix}L_A\\I\end{bmatrix}=QR,\qquad s=Q_A^\top a,\qquad
\beta\mid M,A\sim R^{-1}(s+\xi),\quad \xi\sim\mathcal N(0,I).
$$

Completing the square gives the following log score relative to pure noise for a graph with $j$ of $w$ nominated terms and structural cost $c$,

$$
\ell_M=\tfrac12\|s\|^2-\sum_i\log|R_{ii}|-\log\binom wj-c\log 2 .
$$

The final two terms specify a complexity preference. Keep at most the top three in each available class. Normalize $e^{\ell_M}$ on the retained set to get $w_M$. In the same noise units, if $L_B$ is the new design and $V=L_B R^{-1}$, the predictive law is

$$
q_M(b\mid A)=\mathcal N(Vs,\ I+VV^\top),\qquad b=(y_B-y_0)/\sigma .
$$

This calculation integrates the coefficients. The support itself was nominated and truncated using A. Accordingly $w_M$ is a **working distribution conditional on A**. Full-family posterior calibration does not follow. With independent B, update once using $w'_M\propto w_M q_M(b\mid A)$. Sum over the models in a class or allowed set of classes. The log odds change from A to A and B is the predictive log Bayes factor for that set when both sides have positive mass. Do not multiply this by the probability of the rank decision, which uses the same outcomes.

### Which comparisons carry evidence?

At each time group B events with matching preparation and prefixes of all other inputs. Split a group by current $u$, then split each subgroup by the earlier history of $u$. At each split take orthonormal differences of subgroup means, using the group sizes. For groups of $s$ and $t$ observations the contrast is $(\bar b_s-\bar b_t)/\sqrt{1/s+1/t}$. Stack current splits in $X$ and the remaining splits in $Z$. The first comparison can also contain history effects. The second is sensitive to past differences when the current values agree. Duplicate pairs do not give extra independent coordinates.

Conditional on A and both designs, N implies independent standard Gaussian $X,Z$. Both N and C imply that $Z$ conditional on $X$ is standard Gaussian. These implications come from repeated measurements and orthogonality. They require no assumption that the fitted family contains the true equations.

Use the active graphs' normalized weights to form predictive likelihood ratios. A C graph uses $X$, since $Z$ has its null law. An H graph uses $(X,Z)$. Include the same 10% diffuse alternative as in the [ordered test](PHASE_C_ORDERED_THEORY.md), split equally between current and history scores. This reserve only affects the ranking. Call the weighted ratios $a_i$ and $b_{ij}$ in the next calculation, using indices to distinguish them from the observation vectors.

* Draw $n=400$ independent standard current vectors and $n$ independent standard history vectors for each row. Insert the observed $X$ at row 1 and observed $Z$ at cell $(1,1)$. All reference draws are independent of B outcomes.
* Mark at most the largest $k=10$ history scores $b_{ij}$ in each row. If no history contrast exists, mark nothing. Denote markers by $m_{ij}$.
* Select at most the largest $kn=4{,}000$ values of $a_i+(1+m_{ij})b_{ij}$ over all cells. Discard boundary ties conservatively. If the observed cell is selected exclude N, and if also marked exclude C. With no comparisons or no usable active graph, retain all.

The magnitude control tests $\|X\|^2+\|Z\|^2$ against a chi-squared law and, only after rejection, $\|Z\|^2$ against its corresponding law. It uses the same measurement assumption. An additional comparison reassigns whole events under within-group exchangeability.

## What the algorithm tells the scientist

| Original statement | All remain | C and H remain | Only H remains |
|---|---|---|---|
| Effect required | Unresolved | Effect supported | Effect supported |
| Effect forbidden | Unresolved | Propose relaxing the ban | Propose allowing memory |
| Effect unspecified | Unresolved | Propose adding a response | Propose a response with memory |
| Effect must be current only | Unresolved | Memory unresolved | Propose relaxing the restriction |
| Current versus history ambiguous | Keep alternatives | Keep alternatives | Only the history reading survives |

The five rows are logical consequences of one set. A model kept for illustration can still fail an absolute fit check. H surviving alone leaves multiple possible graphs. Unresolved does not endorse the original wording. Allowing arbitrarily small effects precludes a general certificate of absence.

## Guarantees and their boundaries

**Proposition 1. Conditional protection after adaptive construction.** For a single query fixed in advance, suppose model construction and the choice of ranking depend only on A, known designs and independent randomness. Under the measurement assumptions above, an equivariant table policy obeying the two capacities excludes the true behavior with probability at most $k/n$. This includes all five interpretations together. It permits arbitrary misspecification in the constructed alternatives.

*Proof.* Condition on the inputs to construction. Under N, row permutations and within-row cell permutations preserve the reference distribution including the observed location. Its chance of falling in the selected set is at most $kn/n^2$. Under C, condition also on $X$ and all other rows. The history vectors within the observed row are exchangeable. At most $k$ can be marked. Under H the true behavior remains by construction. Any wrong exclusion implied by the five readings requires loss of that same true behavior. Average over the conditioning variables. $\square$

The protection averages over measurement and independent reference randomness. Seeds preserve the numerical replay. The guarantee does not condition on a fixed pseudo-random realization. Reusing B to choose the query, ranking or graph would require a new analysis. Additional input–output pairs or repeated assessments need joint error control.

**Compatibility of the model family.** On B alone, project the standardized responses off a fixed span containing every shortlisted mean and coefficient loading. Redundant columns may enlarge this span through QR completion. Conditional on A, if the true mean lies in that span and the measurement assumptions hold, the squared residual has a chi-squared distribution with degrees of freedom equal to the number of readings minus the span dimension. Use a separate 0.025 warning level. The union bound gives 0.05 for either a false exclusion or a false warning when both null assumptions apply. Withhold probabilities for an incomplete class list, missing contrast block, saturated span, warning or numerical failure. Passing this check cannot verify the prior or identify the true graph.

**Proposition 2. Computable cost of retaining fewer graphs.** This supplemental result concerns the full *finite nominated* active set with its training weights. Let $u,v$ be the omitted masses of C and H after ranking, measured relative to the full active set. Let $\delta=u+v<1$, and let $\rho$ be the common diffuse fraction. Write $Q$ for the full working alternative distribution including the reserve. Let $d_Q$ and $d_S$ optimize the same nested finite-table problem for the full and shortlisted alternatives. With both contrast blocks, exact rankings and symmetric tie breaking, the expected loss in correct points satisfies

$$
0\le V_Q(d_Q)-V_Q(d_S)
\le (1-\rho)(u+2v)+\tfrac32\rho\delta .
$$

*Proof.* Normalize retained and omitted active alternatives separately and add the same reserve to each to obtain $S$ and $O$. Then $Q=(1-\delta)S+\delta O$. The expected reward for a given policy is linear in this joint law of the class and contrasts. The retained part of the reward difference is nonpositive by optimality for $S$. Rewards are nonnegative and at most one on C and two on H. The omitted part therefore contributes at most the stated bound, since the reserve puts half its mass on each class. When $\delta=0$ the policies attain the same reward. The finite optimum used here follows from [Theorem 2](PHASE_C_ORDERED_THEORY.md). $\square$

For a design without history contrasts, use the same argument with the optimal single-exclusion policy, whose maximum reward is one. With no contrasts both rules retain all classes. The displayed bound is conservative in both cases. It refers to the ideal policies. It does not bound the cost of dropping near ties in floating point, a specific realized decision, model error outside the vocabulary, or a shift in the true distribution.

Omitted mass is computable by summing the tail of each list of training scores when the bounded search has finished. Choose the smallest common list length meeting a desired loss bound **before** B is available. The study fixed length three throughout. The tail calculation was a diagnostic after scoring and did not change a decision.

**Information limit for a fixed design.** After scoring, the independent evaluator can supply the true mean $m$ of a whitened contrast. If its direction were known, the most powerful level-$\alpha$ Gaussian test would reject for a large projection on $m$. Its power is $\Phi(\Phi^{-1}(\alpha)+\|m\|)$. This follows from the likelihood ratio $\exp(m^\top x-\|m\|^2/2)$. Apply the bound to $(X,Z)$ for influence and to $Z$ for a history test controlling error conditional on $X$. A nested history decision must satisfy both limits. Missing coordinates contribute zero under the registered no-comparison policy. This diagnostic is unavailable to the constructor.

## Computational cost

With $w$ nominated terms and limit $s$, there are at most $\sum_{j=0}^s\binom{w}{j}$ supports, 697 for $w=16,s=3$. Graph pruning can reduce this count. The node budget also limits partial configurations. For $N_A$ post-start samples a conjugate fit of size $j$ costs $O(N_Aj^2+j^3)$. Shortlisting limits the number of predictive densities needed on B to nine. With $d$ contrast coordinates and $K$ active graphs of at most $s$ terms, evaluation of the history vectors on the simulated grid is $O(n^2 d(1+Ks))$ after factorization, with current scores reused within each row. The allocation uses linear-time selection in the number of cells. The implementation streams blocks of history vectors and keeps scalar score tables. This cost excludes basis generation, graph operations and the descriptive comparators.
