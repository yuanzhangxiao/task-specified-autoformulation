# Constructing and revising graphs under scientific and observational constraints

Research release 2, frozen at `1b06050b`. [Entry point](../scripts/graph_release/pipeline.py) · [Evidence](PHASE_C_GRAPH_EVIDENCE.md) · [Test design](PHASE_C_GRAPH_MATCHED_PROTOCOL.md)

**What is optimized?** For a finite set of legal edits we can certify the cheapest ways to meet a collection of graph constraints. We can also certify some cases in which an entire set of terms cannot attain a given error. The choice of which nonlinear terms enter this finite search and the joint nonlinear fits remain budgeted approximations. There is no certificate of global forecast optimality.

## 1. The mathematical problem

An input supplies a scientific specification $S$, whole training events with external signals $u$, available auxiliaries $a$, covariates $c$, measured starts, and target observations $Y$. A separate prediction call receives only the starts, supplied signals and times for a new event. No future target sample or simulator equation is a prediction input. Release 2 accepts a limited [portable language](../scripts/graph_release/language.py) and a separate reader for the existing public suite.

Write a graph as $(D,E,I)$. $D$ contains differential states. $E$ contains directed equation dependencies, including dependence through algebraic readouts. $I$ records which exact initial measurements can enter each initial value. Shared unknown constants by themselves transmit no difference between events. Algebraic evaluations must be acyclic. Feedback through a differential state is legal.

A fact $f$ says that $u$ can influence $y$. Its kind distinguishes four meanings.

| Kind | Required representation |
|---|---|
| Path | A nonempty directed walk in $E$ |
| Memory | A route through a dynamic vertex reached by the signal. This can be the differential target itself |
| Delayed path | A dynamic intermediate distinct from both endpoints |
| Initial | An initial edge into a differential state followed by zero or more equation edges to $y$ |

These are **possible** transmissions. Cancellation, shared intermediate variables and weak gains can make actual effects disappear. A decrease in error following one edit cannot establish a unique biological or physical explanation.

Let $F(G)$ be the set of these facts. For a base graph $G_0$ let edit $i$ add a set of vertices and edges $G_i$, have a positive integer charge $c_i$, and use a set $R_i$ of shared resources. A graph may require two edits jointly before a route exists. Define
$$
G_X=G_0\cup\bigcup_{i\in X}G_i,\qquad
C(X)=\sum_{i\in X}c_i+\left|\bigcup_{i\in X}R_i\right|.
$$
Given positive clauses $\mathcal C$, forbidden facts $B$, optional evidence checks $T$ and a concrete fit predicate $A$, find the first $k$ pairs $(C(X),X)$ in increasing cost and lexicographic order, subject to
$$
\begin{aligned}
C(X)&\le L, & F(G_X)\cap B&=\varnothing,\\
F(G_X)\cap C&\ne\varnothing\quad(C\in\mathcal C), &
T(F(G_X))&=1,\quad A(X)=1.
\end{aligned}
$$

A clause is an **OR**. Distinct clauses are conjoined. If only two inputs ever move together, data may force at least one of those inputs. Requiring both would silently add scientific knowledge. The [contrast compiler](../scripts/graph_release/contrasts.py) groups equal designs, checks which distinctions can reach an observation, discards supersets of already necessary clauses, and records a pair, time and observed gap for every hard constraint. Under a known error bound of $\delta$ per reading, a gap above $2\delta$ is sufficient. With a declared independent Gaussian scale, the [simultaneous test](PHASE_C_GRAPH_EVIDENCE.md) replaces this deterministic decision. Without an error contract, the portable route uses descriptive loss only. The old panel has its separately registered sensitivity setting.

### Complexity

Even the unit-cost decision problem with one target and no fitting is NP-complete. Given a set cover instance, make one possible incident edge $u_i\to y$ per set. Give each element a clause containing just those edges whose sets contain it. The cost equals cover cardinality. Conversely the chosen subset is a polynomial certificate for the finite, explicit graph version with a polynomial verification rule. This reduction does not require nonlinear fitting or inference about continuous parameters.

Independent edge choices reduce to set cover here. General path completion does not have the diminishing-returns property. For $u\to z\to y$, the gain of the second edge is zero alone and one after adding the first. Counting already covered requirements and applying the ordinary greedy cover theorem is unjustified. Deletion and replacement of equation terms are implemented by defining a new base rather than pretending that removing edges is monotone.

## 2. Exact finite search with an interruption certificate

[Implementation](../scripts/graph_release/search.py). A queue item fixes selected edits $P$, undecided edits $U$ and a valid inherited lower bound. All other edits are excluded. A statistical test can provide a **separating clause** disjoint from current support and necessary for every acceptable extension. The [conditional method](PHASE_C_GRAPH_CONDITIONAL.md) can provide such clauses without enumerating them in advance.

~~~text
Insert (empty, all edits, 0) into a minimum queue.
While work remains and its lower bound can still reach a top-k cost
    Pop the least bound. Prefer already paid cost on a tie.
    Discard a forbidden path or an admissibly impossible numerical branch.
    Determine a violated requirement, using all cheap clauses first.
    If some requirements fail
        Form the graph containing every undecided edit.
        Discard if even this graph cannot realize a required alternative.
        For each failed clause find edits that can close a last missing link.
        Pack disjoint sets of these edits to raise the cost lower bound.
        Branch on the smallest such set.
    Otherwise
        Test this concrete model and update the incumbent list.
        Branch on all undecided edits to allow scientifically useful extras.
    Within the branch, choose each candidate and exclude earlier candidates.
Return feasible solutions, pending lower bound, work and status.
~~~

**Lemma 1, necessary frontier.** For a missing path, compute the settled suffix by traversing current edges backwards from the destination. Compute a possible prefix by traversing the all-edits graph forward from the source. For an initial fact start at possible initializer destinations. In a successful extension, the last new equation edge of a realizing walk must enter the settled suffix and leave the possible prefix. If no equation edge is new, a newly added initial dependency can reach the suffix, or a newly dynamic vertex on an existing walk can activate the fact. These cases account for the additional frontier entries for initial and dynamic facts. Taking a union over alternatives gives a set $J_C$ of edits that every surviving completion must hit. It is harmless for this set to include edits which eventually prove useless.

**Lemma 2, packing bound.** For any family of disjoint frontiers $J_C$, every completion has cost at least
$$
C(P)+\sum_{J_C\text{ in the packing}}\min_{i\in J_C}c_i.
$$
Each frontier consumes a different as yet unpaid edit. Additional shared resources are omitted from this lower bound, so sharing cannot cause double charging. Greedy packing affects tightness only. One can replace the bound by a fractional hitting-set relaxation without changing correctness if the relaxation is solved or bounded safely.

**Theorem 1, finite exactness.** Assume fixed vertex meanings, monotone fact additions, valid separating clauses, admissible rejection of impossible descendants and a deterministic concrete predicate. On queue exhaustion or when the queue minimum strictly exceeds the $k$th incumbent cost, the returned list is exactly the first $k$ qualifying supports, or all if fewer exist.

*Proof.* A violated prohibition persists in every extension. For positive obligations the all-edits graph is an optimistic upper bound. Lemmas 1 and 2 justify branching and cost pruning. Every nonempty feasible extension contains a first selected member of the ordered branch. The child that takes it excludes exactly the earlier branch members and leaves all other choices available. The children therefore partition surviving completions. At a structurally eligible node the algorithm also tests the current support and keeps searching its supersets, even if fitting rejected this support. Induction over the queue gives the result. The strict inequality preserves ties. $\square$

For one solution let $U^*$ be the best feasible cost found and $L_Q$ the least remaining queue bound, taking a missing value as infinity. Then
$$
\min\{U^*,L_Q\}\le C^*\le U^*.
$$
The analogous statement for the $k$th order statistic uses the current $k$th cost when available. A closed cost gap need not settle which tied solutions to return. With no incumbent there is no finite upper certificate. A branch limit alone cannot establish impossibility.

For $m$ edits the queue visits at most $2^m$ distinct selected subsets. Each child adds at least one edit and a selected subset cannot occur on two paths by the first-member partition. With $n$ vertices, $a$ equation and initialization edges and $p$ distinct queried facts, a simple upper estimate per expanded node, ignoring numerical verification and the statistical oracle, is $O((n+p)(n+a)+p\sum_i |G_i| + m^2 + m\log Q)$ for sparse traversals, frontier checks, child construction and queue operations with constant-time key comparisons. Here $Q$ is queue size. In the Python implementation copying resource sets, tuple comparisons and repeated union operations add polynomial overhead. Worst-case time and space are exponential. A node budget of $W$ limits generated children to $1+mW$. Dense Gram solves and full ODE fits must be charged separately.

## 3. From a graph to fitted equations

The portable generator uses the same policy for every contract. It receives **no list of physical equations**. Developers supplied the grammar, lists of operators, complexity prices, tolerances, numerical optimizer and work limits. Those choices matter.

### First attempt

Scale each signal by the largest absolute training value, using one for a zero signal. Let $s$ be elapsed time divided by the median training duration. The first library considers an algebraic readout anchored at $y(0)$ and filtered contributions. For fixed drives $\phi_i$ a shared mode at rate $\lambda$ obeys
$$
z_\lambda(0)=0,\qquad
z'_\lambda=\lambda\left(\sum_i b_i\phi_i-z_\lambda\right)
$$
for $\lambda=1,4,16$ in scaled time. A separate zero-rate mode integrates the weighted drives. Instantaneous readouts use $\phi_i(s)-\phi_i(0)$. Initial values, levels and deviations enter first. The expanded attempt adds squares, products, smooth saturation, sine and hyperbolic tangent. The first term using a mode pays for that state. Upstream **forecasted** targets are fixed before fitting downstream outputs.

With fixed terms and trajectories, predictions are affine in gains. If $X$ contains the selected and all undecided prediction columns, the residual
$$
\|(I-P_X)(Y-Y_0)\|^2
$$
lower-bounds the least error of every completion. A bound above the allowed residual rules out all descendants. The code uses a numerical margin. The certificate covers the represented columns, fixed upstream predictions and the designated numerical criterion. Poorly conditioned columns may be rejected. An accepted support is evaluated at both integration resolutions. The first-pass alternative list can vary the final equation only.

### Continuous extension

A failed fit can trigger a wider vocabulary. An unread instruction, proved conflict or statistical challenge cannot trigger a more permissive interpretation. The portable extension uses $y$ itself as a differential state. Other outputs can be drivers only in the acyclic order implied by declared dependencies. External signals and covariates are considered without any semantic hints from their spelling. Different input ordering can still affect tie breaking.

1. Construct candidate RHS terms from constants, linear, quadratic and cubic terms, saturation $x/(1+q|x|)$, Hill-type $x^2/(1+(qx)^2)$, $\tanh(qx)$, $\sin(qx)$, products of drivers and selected interactions with the target. For selected inputs apply a transform before or after filtering. A lag satisfies $z'=\lambda(h(x)-z)$, $z(0)=0$. Two serial lags may share a rate. These options include filtered products and do not cover arbitrary hidden dynamics.
2. At fixed trial rates, compute approximate integrals of each operator over each observed interval. Try left-held and linear input interpolation. Compare to measured increments. Rank by the incremental reduction in squared error after refitting retained gains. Reserve space for simple pathways. The width is 16 unique operators out of at most 2,400 seeded columns per equation. Up to six terms, structural cost 16 and 12,000 expanded nodes apply **per equation and interpolation convention**.
3. Run the bounded graph search. The local predicate uses the ratio of unexplained squared increments to total squared increments, with a $10^{-5}$ target. Also retain promising records when this target is missed. Combine up to nine shortlisted equations per output with a beam of width 36. Recheck the complete graph. Nominate up to 12 distinct joint candidates before edits. A certificate for the local predicate cannot certify the accuracy of a free rollout.
4. Optimize the entire initial-value problem with bounded nonlinear least squares, gradients through a Runge-Kutta discretization, and at most 60 evaluations plus 24 for a conditional continuation. Evaluate on grids of three and eight substeps per observation interval. Check gain sensitivities, training errors, sampled domain and mesh agreement. Predict all targets from measured starts and available forcings. Never feed later target observations to a prediction.
5. Nominate changes by the residual rule below. Refit up to the total limit of 16 joint candidates including revisions. Apply the same graph and replay checks to every revision. Among verified candidates within the registered slack of the best mean error, prefer lower cost. Keep up to three models of the winning cost. An incomplete search or multiple competitive supports yields a warning. No verified model yields an abstention.

For an unspecified error law the per-target tolerance is a sum of squared post-start errors at most 1% of fitting variance times the number of samples, with each event at most 5% of that same variance. Bounded errors require the per-sample limit as well. A supplied Gaussian SD replaces the descriptive limits by a chi-square lack-of-fit threshold. That gate is an adequacy check and does not calculate posterior probability. The deployment solver has no theorem of noise identification, numerical uniqueness, continuum positivity or global parameter optimality.

## 4. Why the algorithm changes an equation

For each retained support and each equation consider keeping all terms or dropping one. Let $X$ be the local integrated columns left after the drop, $d$ the observed increments and $z$ a new candidate column. At the current trial rates, refit all linear coefficients. With $r=(I-P_X)d$ and $v=(I-P_X)z$, the reduction in residual sum of squares is
$$
\Delta(z\mid X)=\frac{(v^\top r)^2}{v^\top v},\qquad v\ne0.
$$
This follows by minimizing $\|r-bv\|^2$ over $b$. The redundant case gives zero. QR residualization avoids evaluating a new ODE for every proposed term. With $N$ intervals, $k$ retained terms and $p$ new columns, one block costs $O(Nk^2+Nkp)$ time and $O(N(k+p))$ memory. Within each price class it identifies the largest eligible single-column gain conditional on the retained columns and fixed nonlinear parameters. Deletion is considered separately. Graph admissibility, new rates and outcome predictions all require separate checks.

The nomination score includes a worst-event penalty, other outputs' errors and a complexity premium. This ordering, the beam and the final simplification slack are budget choices. They can miss useful edits. Worsening after revision is possible even if the local loss falls. [The independent matched trial](PHASE_C_ORION_MATCHED_TRANSFER.md) gives a measured instance.

## 5. Verification and limits

The [independent enumeration](../scripts/graph_release/search_study.py) uses a different reachability implementation and a deterministic extra gate that sometimes fails a structurally eligible support. It does not simulate full numerical fitting. Seed 88973 generated 24 problems at each of 9, 11 and 13 possible edits, including cycles, joint actions, starting edges, competing disjunctions and shared charges.

| Quantity | Exhaustive | Bounded search run to completion |
|---|---:|---:|
| Candidate subsets or expanded nodes | 258,048 | 2,247 |
| Calls to the concrete predicate | 10,952 | 273 |
| Problems with the same ordered top three or fewer | 72 | 72 |
| Infeasible within the declared budget | 27 | 27 |

Both search modes agreed with the reference. Of 258,048 subsets, 160,316 were within cost 13. The packing bound made no difference to expanded nodes in this small sample. With 32 expansions for a single best support, all 45 feasible problems had the optimal cost and 61 of 72 problems settled the complete decision including ties or infeasibility. All recorded intermediate brackets contained the exhaustive optimum where one existed.

A second family requires one of three routes for each intervention, with one irrelevant action per intervention. The 20-intervention instance has 80 binary choices. With unequal prices, packing certified the optimum 20 in 58 expansions. Without packing, 4,096 expansions yielded a lower bound of 14 and no solution. With equal prices the packed search found cost 20 and a matching lower bound but left tie ordering unsettled after 4,096 expansions. This favorable constructed example and the explicit failure mode should be reported together. A smaller node count is not a wall-clock speedup of the entire scientific pipeline.

## 6. Existing Phase C prose

The other adapter uses the older public mechanism reader, the [registered candidate and graph completion policy](PHASE_C_GRAPH_PROTOCOL.md), the [protected fitter](PHASE_C_ORION_PROTECTED_FIT.md) and the separate [unspecified-sign route](PHASE_C_ORION_SIGNED.md). It permits joint systems, explicit algebraic outputs and tasks the portable syntax cannot encode. It also inherits a vocabulary developed on the suite. That part of the study is a training-only rehearsal on familiar cases. The independent challenge evaluates the portable policy alone. These are two contract-driven paths within one entry point. Only the latter establishes any transfer to independently supplied new systems.

Reproduce the graph efficiency study with `python -m scripts.graph_release.search_study --root output/graph-freeze-20261219/search-study`. Checkpoints and code identities are verified on resume.
