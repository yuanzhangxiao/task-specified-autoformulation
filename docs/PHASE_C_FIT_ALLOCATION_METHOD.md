# How many fits should a scientific hypothesis receive?

## The decision

**18/6 was a design choice.** The constructor advances one equation term
per round. It fits six candidates before choosing the next parent. Three
rounds cost 18 fits, leaving one round's worth of work in a 24-fit budget.
This reserves the entire numerical search through depth three. It gives
up guaranteed access to the fourth numerical round, which can matter as
soon as fit 19. No law of optimal allocation singles out either number.

The [allocation study](PHASE_C_FIT_ALLOCATION_PLAN.md) asks which search to
advance after seeing the results so far. It retains the
[Milestone A constructor](PHASE_C_TRANSFER_HYBRID_METHOD.md), including
its initialization, rank and projection tests, ODEs, numerical parameter
search, simplicity preference, final gain refit and forecast fallback.

| Search | How a candidate gets a fit |
|---|---|
| D | Rank ordinary equation edits by conditional reduction in fitting residuals. |
| L | Keep the top four ordinary edits. Give up to two other places to Qwen's proposed input and memory type, subject to its specified predictions. Fill any spare places numerically. |
| LF | Use the same nominations as L and allow Qwen's additional mathematical functions on the nominated paths. |

A method coordinates D and **one** guided search H, either L or LF. H has
its own evolving parent. The two searches begin with the same four
candidates. An action buys the next unpaid candidate of the chosen
search. It can be an ordinary edit even in H. A nomination can also be
identical to a numerical edit. We report the number of H actions, the
number of actual nominated fits and the number of retained nominated
terms separately.

## Which work is shared?

One fit has an exact identity given by its ordered fitted parent terms
(including nonlinear parameters) and the proposed next term with all
starting values. The previous linear gains, free text and sponsor IDs
cannot change this calculation. The fitter recomputes every linear gain.
Within one policy a completed fit is charged once. Another search can
read it only once it reaches that very request. Each search uses its own
slot order to break ties and chooses its own parent based on estimation
error. The common shortlist uses the order in which fits were paid for.
Every curve retains its own provenance. A spent fit that fails remains a
charge. Exhaustion of one search transfers work to the other.

Fixed $k$ spends $k$ numerical fits first, then $B-k$ guided fits, with
$B=24$. Setting $k=0$ gives the original guided search. The first four
offers are identical, so $k=0,1,2,3,4$ give the same numerical results
under the current menu. Setting $k=24$ gives D. Fixed $k=18$ allows H
to reuse earlier work before advancing. It can recover an unusual first
term. It need not add a fourth term to the existing numerical winner.

## An objective available during training

Divide each training sample into estimation and an internal reserve
using the original split. Fit nonlinear parameters on estimation data.
For each complete candidate $j$ let $e_j$ be its mean squared error on
the reserve divided by estimation variance. Include a constant model
indexed by zero. For paid set $P$ define

\[
 s(P)=\min_{j\in P\cup\{0\}}e_j,\qquad
 U(P)=\frac{1}{1+s(P)} .
\]

Lower $s$ means that a better candidate is available. The bounded
utility gives each system a maximum of one unit of influence and
diminishes the weight of extreme failures. Its scale is a choice. It
assigns utility one half at one unit of normalized error. It is neither
a posterior probability nor a guarantee about future trajectories.
Reported forecast performance uses ordinary, **uncapped** NMSE.

The final model can be simpler than the one attaining the minimum.
Before refitting, any successful selection has reserve error at most

\[
 s(P)+\tau(s(P)), \qquad \tau(x)=\max(10^{-4},\,0.05x).
\]

This follows directly from the shortlist. The full-training linear refit
and future responses have no such bound. We log refit fallbacks. In
particular, preserving the 18-fit candidate ensures the minimum reserve
error cannot increase relative to that prefix. It does not protect the
winner of all 24 numerical fits.

## What would be optimal?

Let $h$ contain the probes, paid outcomes and search positions available
at decision time. If the joint distribution of unseen fitting results
were known, the finite-horizon decision rule would be

\[
 V_0(h)=U(P(h)),\qquad
 V_b(h)=\max_{a\in\{D,H\}}
 \mathbb E[V_{b-1}(h\oplus(a,Y_a))\mid h,a].
\]

The expectation accounts for later candidates that the next fit may
unlock. Maximizing the score of the next initial column alone can miss
this value. In the simplest counterexample the first move adds no value
and the second unlocks a near-perfect candidate. The marginal benefit
can grow after an apparently unhelpful observation. A standard diminishing
returns guarantee for greedy allocation requires additional hypotheses.

This connects the earlier [evidence decision
problem](PHASE_C_EVIDENCE_DECISION_PROBLEM.md) to a finite implementation.
For related formulations see [Lam, Willcox and Wolpert on finite-budget
optimization](https://proceedings.neurips.cc/paper/2016/hash/5ea1649a31336092c05438df996a3e59-Abstract.html),
[Zhou, Athey and Wager on learning restricted policies](https://arxiv.org/abs/1810.04778)
and [Golovin and Krause on the conditions for adaptive greedy
guarantees](https://arxiv.org/abs/1003.3967). Here we can reconstruct
the consequences of alternative decisions on **past** systems from
complete paired traces. We need no model of transition probabilities,
reinforcement learning, inverse propensity estimates or new experiments
on those systems.

## Two exact results for this search

### Theorem 1. Prefix reduction and the attainable score

Fix two self-contained ordered searches with up to $B$ requests each.
The order can depend on previous fits within the same search. A search
cannot change because of a result outside its own reached prefix.
Numerical outcomes are deterministic conditional on the training task
and frozen proposals. Work has unit cost, with identical requests shared.
Then every final paid set achievable with $B$ fits can also be obtained
by a fixed numerical-first split chosen **in hindsight for that task**.
At most $B+1$ splits suffice.

**Proof.** A path ends with a union of two reached prefixes. Every paid
fit was purchased by at least one prefix. Let $k$ be the number of
distinct requests in its numerical prefix. Buying those $k$ first
reconstructs it exactly by induction on the requests. Consuming the
guided prefix next costs precisely the number of requests in that
prefix outside the first one. The union and cost agree. If no request
remains the conclusion holds with the smaller total cost. The converse
holds because numerical-first splits are admissible policies. This
argument does not assert that the needed value of $k$ is knowable in
advance. Arbitrary tie-breaking by time of payment can change a selected
equation when scores coincide. The set and its minimum are invariant.

In fact the best *available* internal error across every allocation is

\[
 s^\star=\min\{s(D_{1:B}),s(H_{1:B})\}.
\]

No paid fit can fall outside that union and either complete search fits
the budget. The opportunity left by a policy is exactly
$1/(1+s^\star)-U(P)$. All 25 splits also give the largest possible loss
relative to this ceiling, a per-task bound valid for any interleaving.
The audit needs at most $2B$ numerical fits, fewer with overlap. A live
policy may use only $B$. A naive sweep takes $O(B^2)$ prefix moves once
the two ordered lists have been indexed for reuse. The allocation code
checks the identity on every task, with no reference to outer scores.

This reduction would need revision for shared early stopping that changes
another stream's ranking, cross-stream parent generation, jointly updated
rates, or unequal charges with indivisible trials.

### Theorem 2. A sharp guarantee when no previous tasks can be trusted

Let $P_0$ be a prefix both complete searches must visit. Measure improvement
as $U(P)-U(P_0)$. Choose D or H with equal probability and run the chosen
search to completion. Its expected improvement is the arithmetic mean of
the two nonnegative endpoint improvements. It is at least half the best
attainable improvement by Theorem 1.

This factor is sharp for general two-stream problems with these
information restrictions. Consider disjoint tails of length $B-|P_0|$,
with identical observations until their final requests. Only one tail
has a valuable last candidate. A policy cannot reach both last
requests. In one of the two indistinguishable worlds its probability
of reaching the useful one is at most one half. A deterministic policy
can have zero improvement in that world. These are worst-case results
about the available internal score. They do not claim that the least
favorable worlds occur often for this particular solver. We report the
coin rule's expected forecast loss by averaging the two **losses**.
There is no prediction ensemble or extra fitting in that policy.

## Computing an adaptive policy

### Main method. Several decisions with the option of returning

An action purchases a block of six *new* fits, the natural parent update
interval of the existing solver. It specifies $j=0,\ldots,6$ numerical
fits followed by $6-j$ guided ones. A six-fit block need not coincide
with the start of a round within a search. The first action is common.
Before each subsequent block, a policy can ask at most one of four
yes/no questions. Different histories can ask different questions.

1. **Does H lead?** Its best reserve error so far, including shared
   requests it has reached, is smaller than D's by more than the tolerance
   at the smaller error.
2. **Does H have the better starting column?** The next guided edit has
   lower projected estimation residual sum of squares on the same
   screening rows than the next numerical edit. Use the parent residual
   minus the conditional reduction from that column. No nonlinear fit
   is needed for this test.
3. **Has progress stalled?** The previous block failed to reduce the
   best reserve error by more than the tolerance at the new minimum.
4. **Do fitting and selection agree?** The candidate with the least
   estimation error so far falls within the reserve band. Break ties
   here by complexity and then reserve error.

This is a finite set of possible policies. Its restrictions are design
choices. The actual allocations and the questions to ask come from earlier
training histories. The algorithm receives no task name, physical domain,
true law, group membership or information from another seed at decision time.

Let $G$ be the past scenarios with a given observed history and $p$ the
previous action sequence. A scenario is one output and one proposal seed.
Weights sum to one per system, divided equally over sensors and seeds.
Let $Q$ be the set of questions, and $G_q^0,G_q^1$ the partition of $G$
by answers at this history. Write $C$ for the value when an action must
be chosen immediately and $A$ for the value when a question is available.
At the end $A(G,p)=\sum_{i\in G}w_i U_i(p)$. Otherwise

\[
\begin{aligned}
 C(G,p)&=\max_j A(G,pj),\\
 A(G,p)&=\max\left\{C(G,p),\,
   \max_{q\in Q}\big[C(G_q^0,p)+C(G_q^1,p)\big]\right\}.
\end{aligned}
\]

At the root use $C$ because no outcomes have been observed. Never split
on a question with only one answer in $G$. Equal scores favor fewer
questions, then larger numerical allocations in the fixed enumeration
order. Multiply rewards by $10^{12}$ and round to the nearest integer
before summing integer weights for reproducible comparisons.

**Why this is exact.** At each node, a policy either acts immediately or
asks one permitted question and acts on the answer. The two subgroups
are disjoint and can optimize their future decisions independently.
Backward induction therefore searches the full stated class. Every
fixed numerical-first split belongs to this class, so the fitted tree
does at least as well on the calibration objective as the best fixed
split, to within $10^{-12}$ from rounding. This says nothing automatic
about a new system. In the experiment even the best *single*
nonadaptive schedule across all four blocks is computed and recorded.

For $m$ tasks including their sensor and seed replicates, $d$ blocks,
$w$ fits per block and $q$ candidate queries, the table of terminal
utilities has $m(w+1)^d$ entries. The four-block implementation requires
2,401 terminal entries per scenario, from just two fitting traces.
A conservative bound on scenario work after tabulation is
$O(md(w+1)^d(1+q)^{d-1})$ since the two answers to each question
partition the scenarios. The code memoizes subproblems and records their
counts. At deployment there are at most three binary decisions and
24 fitting charges. This computation is practical for a small number
of decision times. Its dependence on that number is exponential.

### A separate control. Switch once after any numerical fit

The six-fit granularity could itself be limiting. This supplemental
control may switch after **any** $k=0,\ldots,B$ numerical fits. It only
observes whether each new numerical result reduced the best internal
error by more than the same tolerance. It cannot return to D after
handing the remaining budget to H, except on exhaustion.

Using the same weights and prior traces, let $G$ share the first $k$
progress bits. Let $U_i(k)$ be the terminal utility obtained by
switching now. If $G_b$ denotes the two possible next progress groups,
compute

\[
 W_k(G)=\max\left\{\sum_{i\in G}w_i U_i(k),\
                  W_{k+1}(G_0)+W_{k+1}(G_1)\right\}.
\]

At $k=B$ only the first option exists. A novel bit at a node with only
one observed answer inherits the pooled continuation. The same induction
proves optimality among empirical stopping policies using those bits.
After the split utilities are known this takes $O(mB)$ visits to
scenario histories because each history belongs to just one prefix at
each depth. It provides a cheap, interpretable alternative when
irreversible handoff is acceptable. Its evidence was specified after the
earlier diagnostic replay and before looking at any prospective answers.

### Controls and commitments

- **Fixed 18/6** and **all 25 splits** use the same paid-result cache.
  The learned fixed split maximizes the same empirical utility, preferring
  the larger $k$ on a tie.
- **Local projection** chooses the next offered start with smallest
  projected residual sum of squares, breaking ties toward D. It needs
  no earlier systems. With a common parent D generally owns the
  highest-ranked remaining ordinary column.
- **Complete both menus** pays for both rounds while parents agree.
  When the two parents differ, choose between those parents by the
  simplicity and reserve rule and continue along that stream. No earlier
  systems are needed.
- **Protect 18 then adapt** forces the first three numerical blocks,
  then learns how to divide the last six.
- **Equal trial sensitivity.** Use the shortest realized parameter
  history across D and both seeds of both guided families for the
  main policies. This includes the original, fixed 18/6, learned fixed,
  learned adaptive, protected adaptive and two local controls. Stop at
  the common count even inside a fit. Only the charged prefix of that fit
  participates. The supplemental one-switch study separately matches
  D, 18/6, the learned policy and the stopping control across both
  families and seeds. The cap is retrospective and cannot guide earlier
  choices. Neither match equalizes language-model inference, screening
  time, memory or algebraic refits.
- **Calibration.** Each earlier task is excluded entirely when replaying
  its own decision, including all outputs and seeds that use its input
  histories. For prospective tasks use all 54 earlier systems with 56
  outputs and 112 scenarios. No earlier held-out score enters the
  objective, but earlier results informed the design. See the
  [simulation](PHASE_C_FIT_ALLOCATION_PLAN.md) and
  [measurement](PHASE_C_FIT_ALLOCATION_TRANSFER.md) plans.

### What the fitted rules actually ask

In the full calibration sample, the best fixed choice for both L and
LF was $k=4$, numerically equivalent to the original guided arm. Both
adaptive trees begin with four shared and two guided fits. For LF, if
H leads at fit 6, buy four more numerical and two guided fits. If it
still leads at fit 12, finish with H. Otherwise finish with D. If H was
not ahead at fit 6, advance H alone through fit 18. Spend the last
block on H only if it leads then. Thus D can return to a previously
bypassed ordinary candidate.

The LF one-switch rule keeps buying numerical fits through fit 3.
If fit 2 improved the best score, continue to 24 when fit 3 also improved
it and switch at 13 otherwise. If fit 2 did not improve it and fit 3
also did not, switch at 3. Otherwise check fit 5. If it helped, finish
with D. If it did not, switch after fit 6. The small number of observed
histories behind some of these branches can make this unstable.
The held-out comparisons assess that risk.

## What is and is not checked scientifically

All candidates still have to pass the original mathematical checks.
After the gain refit, we additionally test the isolated contribution
from every matching driver and memory type at a maintained unit input
and at twice that input, for the original record duration. We check
both each term and their sum. Conflicting interpretations of a shared
route are marked mixed. Open or unobservable predictions do not count
as confirmations. A path that never occurs in the selected model is
absent. A passed probe is a check of a consequence of the fitted model.
It cannot establish a physical mechanism.

For sustained commands we can prove several further facts about an
individual term. The stable linear modes have known limits. An input
map evaluated before an integrator produces a linear ramp when its
value at one is nonzero. Squaring or cubing the integrator state after
integration gives quadratic or cubic growth. A saturating readout may
remain bounded even when the hidden variable grows without bound. For
a post-map outside the known classes the implementation returns
unresolved unless a limit is certified. We make no claim about
cancellation among different routes. These tests do not exclude a
forecast. The original prompts elicit sign and scaling without requiring
a boundedness prediction. A verbal statement is not silently converted
to a formal constraint.

## Uncertainty and limitations

The primary endpoint is full-record, open-loop NMSE on held-out
records, normalized by training variance. Average over events, seeds
and outputs, then systems. Use paired system resampling, stratified
over the three simulator groups, with 10,000 draws and the fixed seed
20261225. Intervals are percentile estimates, conditional on the tested
mixture. The primary contrast is learned LF minus fixed 18/6 LF.
Other comparisons describe behavior and have no multiple-testing
correction. Report the small device panels individually. A count within
the practical tolerance is not a statistical test of equivalence.

One additional predeclared check quantifies how often the learned LF
rule misses the best attainable internal score by more than its
practical tolerance on **either** seed. Let $X_i$ be this binary
indicator on fresh independent system $i$, $p_i=\mathbb E X_i$ and
$\bar p$ their mean. Independence is needed between simulated systems,
conditional on the frozen algorithm and proposal procedure. Identical
distributions are unnecessary. For $t<0$,

\[
 \mathbb E e^{t\sum_i X_i}=\prod_i(1-p_i+p_i e^t)
 \le (1-\bar p+\bar p e^t)^n .
\]

The inequality follows by the arithmetic and geometric mean inequality.
Apply Markov's inequality and minimize over $t<0$ to get
$\Pr(\hat p\le x)\le e^{-n\,\mathrm{kl}(x\|\bar p)}$ for $x<\bar p$,
with the Bernoulli relative entropy. Inverting at $\alpha=0.05$ gives
a one-sided 95% upper confidence bound by solving for
$u\ge\hat p$ with $n\,\mathrm{kl}(\hat p\|u)=\log(1/\alpha)$, taking
$u=1$ if every system misses. Dependence between seeds is allowed.
Unmodeled dependence across systems, for example from a shared service
failure, would invalidate the inference. This bound concerns a
predeclared internal opportunity event on the synthetic design. It is
not a physical-device, structure-recovery or forecast guarantee.

## Reproducible commitments

| Item | Fixed identity |
|---|---|
| Registered simulation plan | `bf014571` |
| Simulation enrollment | `d560e759b8052bfe3daf82651c146a1ccdc5dc2d0bf9bb36d32e88169b7de2a0` |
| Additional physical enrollment | `51cdd5189f1f2fcb4877d4ebf9b27dd9cdf19f29b7ed64ee86cc60ac38a0dd52` |
| Numerical solver and empirical planner | `0853e036` |
| Main comparison | `8baff568` |
| Main calibration including all exclusions | `18bf6b590acbe2903e9a2e56afe53d24c2f19d5239338551562f58e62c4edfcb` |
| Single-switch calibration | `6f7e8061111e9cd987e36cdcfe0250ad0cc389615c24a9559088c13eb643d2e5` |

[Allocator](../scripts/fit_allocation/market.py) ·
[Offline enumeration](../scripts/fit_allocation/lattice.py) ·
[Planning](../scripts/fit_allocation/planning.py) ·
[Single switch](../scripts/fit_allocation/stopping.py) ·
[Independent deployment](../scripts/fit_allocation/standalone.py) ·
[Consequence checks](../scripts/fit_allocation/consequences.py)
