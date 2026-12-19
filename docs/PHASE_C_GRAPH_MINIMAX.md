# When an equation can be eliminated before fitting

19 December 2026 · [Release](PHASE_C_GRAPH_RELEASE.md) · [Search](PHASE_C_GRAPH_SEARCH.md) · [Timing protocol](PHASE_C_GRAPH_COMPUTE_PROTOCOL.md) · [Follow-up protocol](PHASE_C_GRAPH_SPAN_PROTOCOL.md)

A graph clause can come from scientific text, an observable contrast, or a numerical impossibility shared by many equations. All three have a common logical form. **At least one of these edits must be present.** The edited mechanisms still have to pass a fit and a replay. Here we derive the last kind of clause, measure its cost and describe when it is weak.

## 1. What the frozen procedure can prove

Let $X$ be a finite set of prediction columns. These can be nonlinear in prescribed inputs, such as a response to a product filtered at a fixed rate. For this calculation the predictions are affine in the unknown gains. The columns, including all earlier fitted equations, interpolation and integration mesh, remain fixed. Let $r=y-y_0$ be the measured change from the known initial value. The user specifies a per-observation bound $b\ge 0$. For support $S$ define
\[
d(S)=\min_a\|r-X_Sa\|_\infty .
\]
Any constraints on coefficients or signs can only increase the minimum.

**Proposition 1.** A nonzero row combination $z$ gives the following necessary condition on every feasible support.
\[
 |z^\top r|>b\|z\|_1
 \quad\Longrightarrow\quad
 S\cap \{j : z^\top X_j\ne 0\}\ne\varnothing.
\]
If the right set is empty then the entire finite dictionary fails. A witness can eliminate thousands of supports with only one verification.

*Proof.* Otherwise $z^\top(r-X_Sa)=z^\top r$ for every choice of gains. The absolute value of the left side is at most $\|z\|_1\|r-X_Sa\|_\infty$. Divide by $\|z\|_1$. Equality at the reported tolerance is allowed. $\square$

**Proposition 2.** For a fixed rejected support of rank $k$ there exists such a separating vector with at most $k+1$ nonzero entries and $X_S^\top z=0$. In particular the lower bound can be tight.
\[
 d(S)=\max_{\|z\|_1\le1,\ X_S^\top z=0} z^\top r .
\]

*Proof.* Write the primal as minimizing $t$ subject to $\pm(r-X_Sa)\le t\mathbf1$, with $t$ free. Its two nonnegative multiplier vectors have total mass one. Their difference is $z$. Conversely any feasible $z$ can be split and padded equally on the two sides to achieve total mass one. The primal is feasible with finite optimum, so linear programming duality gives equality. An optimum of this bounded dual can be chosen basic. There are at most $k+1$ independent equalities, giving the stated sparsity. With rational observations, a rational basic solution can be scaled to integers. $\square$

**How it runs.** [minimax.py](../scripts/graph_release/minimax.py) first considers rows with $|r_i|>b$. It then uses a numerical LP to suggest feasible gains or a few witness rows. For the latter it reconstructs an integer vector in the exact left kernel, checks the strict inequality, computes the entire set of possible repairs and propagates the clause to future subsets. A returned gain is checked independently on *every* row as a rational number. The solver may miss the right rows, especially near rank deficiency. An unverified answer, a downstream fit refusal or an interrupted LP is unresolved. The theorem is an existence result. The implementation does not enumerate every basic solution.

The cost of verifying a proposed combination of $s$ rows against $m$ columns is $O(sm)$ arithmetic operations after building the kernel, which costs $O(s^2|S|+s^3)$ by elimination. These are arithmetic counts. Integer bit lengths matter. A solver-independent exhaustive search could try up to $\sum_{j=1}^{k+1}\binom{n}{j}$ row sets. Enumerating minimal dependent sets and checking their one-dimensional kernels suffices for a positive optimum. This is usually too expensive. Cost-first graph search may still require exponentially many supports. [bounded.py](../scripts/graph_release/bounded.py) limits this particular recovery to at most 28 shortlisted terms, three terms in a support, cost seven, 12,000 expanded nodes and 128 numerical attempts per output. It follows an eligible bounded-error numerical abstention. It cannot override a scientific conflict, failed guard or unparsed sentence.

## 2. Why the savings vary

Each of 60 [finite design controls](../scripts/graph_release/separation_study.py) has four inputs, 12 training events and 12 candidate terms. For every input we offered its level, square and filtered history. The same random schedules are masked to vary one, two, or all four signals at once. A response uses three or four terms. The bound is 0.005, the maximum simulated perturbation 0.003 and the term cap three. Half the cases have a public disjunction. We allowed 300 solver attempts and 5,000 graph expansions to study pruning. These are diagnostic budgets. Each arm still verifies solutions and attempted exclusions.

| Design | Attempts without propagation | With sparse clauses | Reduction | Median wall seconds, without / with | Complete decisions, without / with |
|---|---:|---:|---:|---:|---:|
| One active input | 4,571 | 80 | 98.25% | 2.544 / 0.088 | 19 / 20 |
| Two active inputs | 4,571 | 616 | 86.52% | 2.924 / 0.517 | 17 / 19 |
| All four active | 4,571 | 4,561 | 0.22% | 3.175 / 3.310 | 16 / 16 |

An attempt can be the direct check of the empty support. Both arms found the same best cost or had no incumbent in every case. A complete decision means a least cost or infeasibility inside this dictionary has been established. A witness on a dense row usually says only that some column is needed. Exact verification then costs more than the saved fits. The separate [structural comparison](PHASE_C_GRAPH_SEARCH.md) took 2.136 s by exhaustive enumeration versus 0.049 s by graph search for the same ordered answers on all 72 instances. All times use the median of three alternating passes and include the relevant checks within the solver. They exclude problem generation and file I/O. A gain here does not predict the cost of constructing a whole scientific model.

## 3. Deriving stronger disjunctions from the whole library

This follow-up is separate from the frozen procedure. It uses all rows, including the dense designs. Write $X=X_B R$ for a full column rank basis in original order, and $H=X_B^\top X_B$. Let $\hat a=H^{-1}X_B^\top r$, $D=\|r-X_B\hat a\|_2^2$. If $D>nb^2$ then no subset can work. For each coordinate $j$ let $J_j=\{i:R_{ji}\ne0\}$.

**Proposition 3.** The exact best squared error when omitting every member of $J_j$ is
\[
    D_{-j} = D+\frac{\hat a_j^2}{(H^{-1})_{jj}}.
\]
Consequently $D_{-j}>nb^2$ implies $S\cap J_j\ne\varnothing$ for every feasible support. When the library has full column rank these are singleton necessities. A redundant column can make a **disjunction** essential while none of its individual terms is necessary.

*Proof.* The retained columns are in the span of the basis with column $j$ removed and include that entire smaller basis. Least squares in that span minimizes $D+(\hat a-a)^\top H(\hat a-a)$ subject to $a_j=0$. The optimal change is $\hat a_j H^{-1}e_j/(H^{-1})_{jj}$ by completing the square. Finally $\|e\|_2^2\le n\|e\|_\infty^2$. $\square$

The formula is exact for squared loss. The conversion to a uniform bound can be loose by a factor of $\sqrt n$ in norm for a single concentrated error. It is sharp for constant absolute errors. One can check all coordinates in $O(nm^2+m^3)$ arithmetic operations and $O(m^2)$ extra streaming storage for the Gram system. [span.py](../scripts/graph_release/span.py) also stores the scaled input columns. It rescales each column and the exact measured-minus-start vector separately into integers, reduces the augmented normal equations over the rationals and uses private edit markers to convey the cuts to the existing graph search. No marker changes costs or any scientific path. A redundant design can need a second reduction of the independent block. Different choices of basis can give different valid clauses.

**Scope.** Allowing newly optimized rates or revised upstream equations changes the column span. A proof for one set of columns must be dropped when the set changes. A nominal matrix error $\|\Delta X_j\|_\infty\le e_j$ could be accommodated with bounds $|a_j|\le A_j$ by increasing $b$ to $b+\sum_j e_j A_j$ for exclusion. Without such bounds this argument gives no certificate for the underlying continuous dynamics.

## 4. Matched measurements of the stronger calculation

The [registered follow-up](PHASE_C_GRAPH_SPAN_PROTOCOL.md) retains the sparse tests in both arms. We first replayed the known design family (60 instances), then used the next 40 previously unused random indices under each of three designs. These are new draws from the same generator. The second and third signal levels reuse these same inputs and responses scaled by 0.1 and 0.001 with the original tolerance. They do not provide additional independent trials.

| Cases | Design | Sparse / combined attempts | Incomplete, sparse / combined | Wall seconds | CPU seconds |
|---|---|---:|---:|---:|---:|
| Earlier 20 | One | 80 / 15 | 0 / 0 | 0.128 / 0.081 | 0.128 / 0.080 |
| Earlier 20 | Two | 616 / 15 | 1 / 0 | 0.730 / 0.487 | 0.727 / 0.484 |
| Earlier 20 | Four | 4,561 / 15 | 4 / 0 | 4.790 / 0.520 | 4.760 / 0.511 |
| New 40 | One | 150 / 30 | 0 / 0 | 0.228 / 0.140 | 0.228 / 0.140 |
| New 40 | Two | 1,271 / 30 | 3 / 0 | 1.455 / 0.953 | 1.450 / 0.950 |
| New 40 | Four | 8,599 / 30 | 12 / 0 | 8.489 / 0.988 | 8.377 / 0.985 |
| 0.1 × response | One | 150 / 33 | 0 / 0 | 0.224 / 0.148 | 0.223 / 0.146 |
| 0.1 × response | Two | 1,271 / 30 | 3 / 0 | 1.418 / 0.948 | 1.416 / 0.946 |
| 0.1 × response | Four | 8,599 / 30 | 12 / 0 | 8.612 / 1.022 | 8.535 / 1.020 |
| 0.001 × response | One | 60 / 60 | 0 / 0 | 0.083 / 0.163 | 0.080 / 0.161 |
| 0.001 × response | Two | 60 / 60 | 0 / 0 | 0.069 / 0.950 | 0.069 / 0.949 |
| 0.001 × response | Four | 60 / 60 | 0 / 0 | 0.078 / 1.018 | 0.078 / 1.016 |

In the primary fresh comparison the count fell from **10,020 to 90**. All 120 decisions were complete, with 90 minimum costs and 30 proven infeasibilities against 105 complete decisions without the extra screen. No best known cost or absence of an incumbent differed in any comparison. The generator is intentionally favorable to the new calculation. It places a small number of terms *inside* a well-excited, low-dimensional dictionary. With many alternatives that can substitute for each other, each deletion may leave the response almost unchanged. Exact arithmetic can be slow for wide tables. We have no basis for extrapolating these factors to an arbitrary inverse problem. Timings were paired inside each study on an arm64 workstation under varying background load. Compare within rows.

**When to skip the calculation.** The weakest signals make the projection an expensive no-op. For every deleted span, $D_{-j}\le\|r\|_2^2$ by setting every gain to zero. When $\|r\|_2^2\le nb^2$ no clause above can be generated. This condition costs only a single pass over the $n$ readings and can stop as soon as the sum exceeds the threshold. It does **not** waive public constraints or prove that the zero predictor meets every pointwise bound.

A [separate follow-up](../scripts/graph_release/span_gate.py) repeated the weakest cases, comparing identical winning supports, fitted values and search records, apart from the skipped projection details. All 120 calls could skip. Median wall seconds for always computing / skipping / ordinary sparse fitting were 0.1160 / 0.0503 / 0.0520 with one input, 0.8304 / 0.0528 / 0.0557 with two, and 0.8829 / 0.0566 / 0.0594 with four. Small differences from sparse fitting alone are timing noise. This experiment followed the negative result and is exploratory.

## Reproduction

Use fresh output directories to repeat timing. Reusing a directory replays the sealed observations, including their original execution times. The [unit tests](../tests/test_graph_release_span.py) recompute every reduced error by independent rational Gram-Schmidt and check every small admissible subset, including zero and duplicate columns, equality at threshold and nonrepresentable subtraction.

~~~bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
d=output/compare-proofs
python -m scripts.graph_release.search_study --root "$d/search-study"
python -m scripts.graph_release.separation_study --root "$d/separation" --replicates 20 --workers 3
python -m scripts.graph_release.timing --root "$d/timing" --archive "$d"
python -m scripts.graph_release.span_study --root "$d/span"
python -m scripts.graph_release.span_gate --root "$d/span-gate"
~~~

The sparse minimax recovery is part of the frozen estimator. Whole-library projection and the shortcut are candidates for the next version. None of these controls changed a release decision.
