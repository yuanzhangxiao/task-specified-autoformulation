# Which checks and fitting improvements reach a decision?

31 December 2026 · [Search the register](PHASE_C_INTEGRATION_AUDIT_REGISTER.md) · [Reproduce the evidence](PHASE_C_INTEGRATION_AUDIT_REPLAY.md) · [Proposed repair study](PHASE_C_INTEGRATION_PLAN.md) · [Pipeline versions](PIPELINE_VERSIONS.md)

**There is an integration gap at candidate generation.** An earlier implementation can infer necessary sets of input histories before it even sees a graph. Another can propose direct or mediated repairs. The current constructor does not pass those constraints to its two initial proposal streams. Much later a different check can spend three fitting slots on a missing dependency. That check already fixes some failures. Its timing, eligibility and menu limit what it can fix.

**There is also a gap between the objective and the acceptance tests.** The current fitter estimates parameters jointly with useful numerical safeguards. It normally minimizes trajectory error. A response, a companion output or an event that will matter at acceptance often has no dedicated term in the fit. The older project has solvers for these problems. Some use very different model representations.

This is a training-only integration audit at `1029e671`. No production decision, objective, threshold, archived result, prompt, or forecast changed. No archived system was refit and no language call was made. The three synthetic studies have previously been examined, so these counts diagnose the current system. Prospective performance requires new systems.

### Three decisions for the next version

* **Move the history check before ranking.** Across 432 archived assignments, 93 library winners failed the fixed pointwise check. Only 28 exceeded the 0.10 mean-error floor. A low floor can coexist with a definitive local contradiction.
* **Keep public obligations and measured adequacy separate.** After all the existing corrections, 24 of the 25 remaining conflicts still carried formal support. An optional auxiliary can be empirically necessary.
* **Compare location and fitting separately.** The nine remaining assignments on the fresh panel reduce to three distinct fitted endpoints. One missed a worst-event guard, another missed only the gain threshold, and three legal attempts on the third system failed numerical checks.

[Audit scope](#what-we-counted) · [History](#how-the-pieces-came-apart) · [Mathematical meaning](#what-missing-input-evidence-establishes) · [Noise](#noisy-observations) · [Earlier five](#the-earlier-14-of-15) · [Current nine](#why-nine-fits-remain) · [Fitting](#what-fitting-really-does)

## What we counted

The [register](PHASE_C_INTEGRATION_AUDIT_REGISTER.md) follows a capability from its implementation to the place where it can change an outcome. Each row has source links and limitations. A check that runs only in a retrospective report receives no decision credit. A fitting subroutine that accepts a weight receives no credit for using it when the caller passes an empty list.

| Scope, cumulative within this table | Routine | Conditional | Partial | Report only | Outside this route |
| --- | ---: | ---: | ---: | ---: | ---: |
| Checks, discovery reference | 16 | 13 | 11 | 5 | 65 |
| Checks, plus deterministic functions | 16 | 20 | 11 | 4 | 59 |
| Checks, plus routed continuation | 16 | 26 | 12 | 4 | 52 |
| Checks, plus simplification and backup | **16** | **29** | **12** | **5** | **48** |
| Fitting, discovery reference | 13 | 4 | 4 | 0 | 47 |
| Fitting, plus deterministic functions | 13 | 9 | 4 | 0 | 42 |
| Fitting, plus routed continuation | 13 | 11 | 5 | 0 | 39 |
| Fitting, plus simplification and backup | **14** | **12** | **5** | **0** | **37** |

The 110 check rows and 68 fitting rows are curated questions, including safeguards, competing methods and missing connections. They overlap and differ in scope. For example, fitting with sensitivities and ranking with sensitivities answer different questions. There is no meaningful single percentage of previous work lost. A specialized solver for a restricted family can sensibly stay separate.

I indexed all **3,827** pre-audit Python files under `scripts/` and `src/autoformalism/`, plus **2,384** Python files under `tests/`. The register resolves **457** source links. Five synthetic checks observed at least one linked symbol for 106 rows, including shared helpers and setup code. That count alone cannot tell us which checks affected a decision. For the archived runs I also followed the actual menus, model choices, fit receipts, stage transitions and rejection reasons. The review covers named capabilities at this snapshot. It does not prove semantic completeness for all historical branches, notebooks or dynamic dispatch.

## Where behavior diverged

| Implementation | How to interpret it |
| --- | --- |
| [Earlier search](../src/autoformalism/search/preproposal_screen.py) and [repair generator](../src/autoformalism/search/topology_repair_generator.py) | The old front end can infer alternatives such as “at least one of these histories” and trace permissible initialization. It can propose a direct edge or a new memory in its own graph language. It is reachable in other workflows. The current process constructor never consumes that table. See C94–C97. |
| [Official December 23 release](PHASE_C_FORMAL_FREEZE.md) | A separate deterministic release with its own [connected path](../scripts/protected_rehearsal/connected.py), joint response recovery, earlier protected and signed engines, and fallback rules. It excludes the optional feature experiment. This audit does not revise the official release. |
| [December 28 discovery freeze](PHASE_C_VERIFICATION_REVISION_FREEZE.md) | Uses public formal roles and an interpretation. Four initial sketches are allowed in the hybrid mode. [Two initial streams](../scripts/model_discovery/construct.py) can each spend 20 numerical starts. Unmet actionable **binding requirements** can reopen deterministic revision for two batches of ten starts. A formally supported winner may stop with a data contradiction. See C12–C20 and C62–C70. |
| [Function library](PHASE_C_FUNCTION_REVISION.md) | Up to seven more starts. Local sensitivity, refit and repeated-design checks inform function search. A scalar replacement or addition is restricted to signals already allowed at that rate. It cannot introduce a missing ancestor by itself. |
| [Routed continuation](PHASE_C_PROTECTED_FUNCTIONS_REPLAY.md) | Up to three further starts. This mode must be requested. It can try graph changes, a restart, or proposals of new functions. The default `protected` mode and the earlier `auto` command differ. An optional postfit LLM graph dialogue is a separate experiment. The graph repairs here are algorithmic. |
| [Combined continuation](PHASE_C_ROBUST_TRANSFER_REPLAY.md) | Up to three further starts, including a direct link when eligible, reductions or blends. A numerical backup can replace an invalid forecast. If all options fail, persistence repeats the measured initial output. Neither a backup nor persistence earns mechanism credit. The independent pathway report cannot reopen selection. |

### How the pieces came apart

The history shows several active research programs with distinct callers. The dates below identify code introductions or changes in this checkout. A commit date alone does not establish which experiment used a feature.

| Date and commit | Work that already existed | What reaches the current route |
| --- | --- | --- |
| Sep 20, `bdea58e9` | [Opt-in dependency corrections](../src/autoformalism/search/function_dependencies.py) could revise a term's sources during staged function construction. They required explicit authority for substantive changes. | The current scalar extension keeps the existing arguments. Changing dependencies belongs to graph construction or revision. |
| Oct 14, `4800ffa7` and Nov 20, `3b02e599` | [Topology compatibility](../src/autoformalism/search/topology_compatibility.py) and [two repair operators](../src/autoformalism/search/topology_repair_generator.py) were exercised in a [topology trial](../src/autoformalism/research/topology_repair_trial.py). | Those operators consume an earlier draft and initialization representation. No adapter supplied their result to today's initial proposals. |
| Nov 22, `d0cdf11f` and `eee282af` | An [input screen](../src/autoformalism/research/preproposal_cases.py) and a [graph-first repair experiment](../src/autoformalism/research/preproposal_graph_repair.py) could run on training evidence before fitting. The [old topology stage](../src/autoformalism/research/preproposal_topology.py) checked realized roots. | This is the most directly reusable logic. The audit exercises the source constraints on the new roles, in a separate run with no authority over ranking. |
| Dec 11–16, `4c591428`, `82e72c41`, `5cf55160` and `52dd1c5d` | [Alternative scales](../scripts/diagnose_reference_losses.py), [initial checks in fold generation](../scripts/export_construction_folds.py), [rare-block protection](../src/autoformalism/research/fit_recovery_protected.py) and [broader error floors](../src/autoformalism/research/structural_error.py). | The present route uses pooled target scaling, selected order checks and a later equality test. The alternate objectives, broader floors and rare-block optimizer are separate. |
| Dec 22, `ac9aeca2` and `2ffcb846` | A [response optimizer](../scripts/protected_rehearsal/alignment.py) and [feature-specific refit](../scripts/feature_revision/fit.py) have explicit callers. | The earlier connected rehearsal uses response alignment. The feature trial is a separate policy. Neither optimizer is the current discovery least-squares step. |
| Dec 26–27, `4a4ad5fb`, `5cc15283`, `34b98732` and `ab85edc9` | Shared numerical kernels, optional contrast objectives, typed process verification and the new constructor. | The new [revision trigger](../scripts/verification_feedback/revise.py) returns immediately for a supported reading. The [solver adapter](../scripts/verification_feedback/solver.py) submits an empty contrast list. These two decision points explain much of the gap. |
| Dec 30–31, `4106a392`, `88baab10`, `62d58108` and `c69f999a` | Local repair, compact selection, retrospective [intake audit](../scripts/robust_transfer/intake.py) and [pathway reporting](../scripts/robust_transfer/pathways.py). | The first two can change the winner late. The intake audit and final report describe decisions already made. |

The unifying problem is at the interface. The newer proposal code consumes roles, preferences, typed hints and validated sketches. A candidate's distinguishing-history clauses are absent from those arguments. The numerical solver has a place for projections, yet the training call supplies none. A passing helper test cannot detect either omission.

### How an input disappears

1. [Input preferences](../scripts/feedback_paths/nominate.py) prioritize explicitly designated drivers, then alignment with observed increments. Additional slots favor designated and required signals. A permitted auxiliary with independent evidence can be absent from the descriptors.
2. The positional constructor and the joint search share those descriptors. Hints and initial sketches can add other possibilities. The joint shortlist [ranks formal gaps](../scripts/joint_construction/requirements.py) and [screens particular order violations](../scripts/joint_construction/bounds.py). The positional stream has different screening. Neither needs to account for the distinguishing sets of histories. A partial-order bound is useful for a different question.
3. [Scientific revision](../scripts/verification_feedback/revise.py) responds to the supplied obligations. “This channel may be used” creates no obligation to use it. Satisfaction of the reading and consistency with training evidence are independent.
4. [Routed diagnosis](../scripts/protected_functions/diagnosis.py) traces declared ancestors, groups matching histories and isolates one omitted channel at a time. An [opportunity rule](../scripts/protected_functions/opportunity.py) controls whether the graph branch is actually reached. [Candidate edges](../scripts/protected_functions/routes.py) can target an existing measured or hidden rate that already leads to the destination. They can be additive or modulated by an existing factor. The branch does not generally introduce a new latent stage or bridge a separate state that already carries the signal.
5. The late [simplification pass](../scripts/robust_transfer/menu.py) can give the direct link another chance. The paper trail includes exact duplicate starts across these two stages. Acceptance still requires numerical, scientific and accuracy checks. Detection, an attempt, passing the checks and selection are four different events.

## What missing input evidence establishes

For an output $y$, follow all arrows **backwards** through measured and hidden states, feedback loops, initializers and the observation map. The resulting external time series are its visible drivers. Here the drivers include both the required control and any permitted auxiliary schedule. Covariates and **all** measured starts are required to agree. That last restriction is conservative.

If two events have the same visible forcing **history through time $t$**, the same relevant preparation, and the same parameters and time convention, the equations for the ancestors form a closed system with the same initial value problem. Uniqueness forces identical predictions through $t$. This holds with feedback. The current clean pulses and steps use piecewise linear interpolation, so the recorded prefix includes the end knot. Another interpolation or observation convention needs its own comparison rule.

**With exact data, one genuine difference is enough to rule out an exact fit by that graph under those assumptions.** No better optimizer, arbitrary nonlinearity of the existing arguments, or larger parameter budget can distinguish those events. The model can still be a useful approximation. If starts, preparation, time origin, event effects, resets, unknown forcing or input measurement differ, the premise can fail. Clean numerical simulations can have a small integration or storage tolerance. Tiny floating differences are not evidence of new physics.

| What differs between otherwise comparable events | What follows |
| --- | --- |
| Only one permitted external history $u$ | A model fitting both needs a way to convey that difference to $y$. It may already do so through another observed state. There is no proof of a direct $u$ term in $\dot y$. |
| Several always changing together | At least one of those histories must be distinguishable. They may be substitutes. A leave-one-input-out diagnostic can miss all of them. |
| Nothing, even with every supplied history included | Check the observation contract, preparation, noise or missing information. Adding edges between existing signals alone cannot resolve it. |
| The graph contains a path with a coefficient currently zero, or net cancellation at this fit | A coefficient or activation problem is possible. A sampled zero cannot rule out the entire structural family. Exact cancellation for every legal coefficient would be stronger evidence. |
| Only the current signal values match | History can persist in a state. The graph need not be wrong. |

Here **equation arguments** are broader than **external histories**. For example, $\dot x=u-x$ and $\dot y=x-y$ allow $u$ to affect $y$ without $u$ in the second rate. If $x$ is already modeled on another branch, testing $x\to y$ makes sense. If $x$ is measured, use its predicted evolution in an open-loop forecast. Feeding its future observations into the prediction would answer a different question. Equal full local rate arguments at the same time require equal derivatives for a deterministic current-state rate. Equal observed levels at one time do not establish equal derivatives or equal hidden states. Finite differences also need error control.

### Three quantities with different jobs

Let $i$ index events, $j$ post-start knots, $q$ outputs, and $s_q$ the pooled training population SD including measured starts. With $E$ events, $Q$ outputs and $n_i$ scored knots, $w_{ijq}=1/(EQn_i)$. Partition the scored observations for each output into disjoint classes $C$ with the same visible histories through the same time. The best unrestricted common value is their weighted mean. Therefore training NMSE obeys

$$
L(G,\theta)\ \ge\ B(G)=\sum_q\sum_C\sum_{(i,j)\in C}
w_{ijq}\frac{(y_{ijq}-\bar y_{C,w})^2}{s_q^2}.
$$

The bound allows an arbitrary common value in each class. The ODE may do much worse. Avoid summing overlapping pair errors or different lower bounds on the same residuals.

* **Pointwise impossibility.** If the range of one class is $\Delta$, a common prediction misses at least one member by $\Delta/2$. The [older preflight](../src/autoformalism/research/discovery_checks.py) records a strict pointwise flag when this exceeds $0.01s_q$. That is an operational tolerance. The exact theorem needs only a genuine nonzero range.
* **Mean target.** $B>0.10$ proves the graph cannot meet a particular 0.10 mean goal. $B\le0.10$ establishes no feasibility. This was a separate older test. It was never the sole gate for the late router.
* **Priority for a repair attempt.** The later router holds every other supplied history fixed and calculates a bound for one missing driver and target. It asks whether that contribution exceeds $\max(10^{-4},0.05L_{\rm incumbent})$. That rule prices an intervention. It is neither a test of noiseless equality nor a statistical significance level. A better incumbent with the same graph can cross this threshold with **no change** in the underlying contradiction.

The flat-trajectory intuition is useful at the **local** level. If the same points and weights define both variance and error, predicting their pooled mean gives NMSE exactly one for nonconstant data. Here starts enter the scaling but are excluded from scoring. A low-variation event can contribute very little relative to pooled variation if its level is also predicted well. Long common segments, other targets and rare interventions can dilute a local failure. A prediction using a separate true mean for each future event would itself require unavailable information.

In the first panel's `s09`, `train_004` and `train_003` start together at 0.100795 and have the same primary control history. At time 8 the auxiliary is −1 versus +1. The observations are −0.330509 and +0.188336. At least one absolute error must be **0.25942** or more. Yet the weighted floor is only **0.014974**, or 41.1% of the library model's 0.036466. The actual pooled-mean predictor scores **1.01110**. The late routed model gets 0.015241. The floor diagnoses a missing distinction even when the new model does not beat the old theoretical floor.

### Noisy observations

When measurement errors are independent Gaussian with known SD $\sigma$, fixed exact starts and inputs, a single predeclared pair gives $Z=(Y_1-Y_2)/(\sqrt{2}\sigma)$ under equality. For unequal SDs or correlated readings use the variance of the **difference**, including the covariance. For a fixed collection of disjoint observation classes with iid errors, split each visible class into full-input subclasses. Test the variation **between** these subclasses. Scatter among replicates of an identical full history cannot be attributed to the omitted input.

In the iid case the between-subclass sum of squares divided by $\sigma^2$ is $\chi^2_d$ under equality, with $d=\sum_C(k_C-1)$ where $k_C$ counts full histories inside $C$. This is an orthogonal projection on differences of group means in observation space. Its statistical weights follow the noise model. The NMSE weights have a different purpose. A group with one full history gives no test of this input.

For illustration, put a proper $N(0,\kappa^2 I)$ prior on the alternative mean in the $d$ orthonormal contrast directions measured in noise units. For observed statistic $T$ the Bayes factor against equality is

$$
{\rm BF}_{10}=(1+\kappa^2)^{-d/2}
\exp\!\left(\frac{\kappa^2 T}{2(1+\kappa^2)}\right).
$$

A single gap $4\sigma$ gives $T=8$ and a two-sided null tail probability of 0.00468. With $\kappa=2$, the posterior for a nonzero contrast is 91.65% under a 50% prior, or 9.98% under a 1% prior. These answer an explicit comparison about mean differences. Neither the tail probability nor the posterior gives a prior-free probability that a specific graph is false. Other ways of violating the contract remain possible.

[The calculation](../scripts/integration_audit/equality.py) is an illustration, separate from model selection. In practice fix contrasts independently of the responses, adjust across tested claims or use untouched training groups for confirmation. For known covariance whiten in the contrast subspace. For matched exchangeable events, preserve the whole event when permuting. For bounded deviations require a gap larger than the sum of the error radii. If noise, interpolation or initialization is uncontrolled, record uncertainty. An iid pointwise test on repeated or serially correlated rows can create arbitrarily strong false evidence.

### A safeguard for a graph search on noisy data

A practical option is a simultaneous error envelope. Fix the eligible training observations by the design and masks before reading their levels. For $N$ observed target values with exact starts and known marginal Gaussian noise scales $\sigma_i$, take

$$
I_i=[Y_i-r_i,Y_i+r_i],\qquad
r_i=\sigma_i\Phi^{-1}\big(1-\alpha/(2N)\big).
$$

By a union bound, all true means lie in their intervals with probability at least $1-\alpha$, even under dependence. On that event any true equal-history graph must have a nonempty intersection of the intervals in **every** forced-equality class. This protects the exclusion step even if the graphs are proposed adaptively on these same observations, provided their equality implications are valid, all eligible observations are covered, and schedule, preparation and measurement assumptions stand. It gives a conservative set of nonexcluded graphs. A survivor can still be wrong.

For fixed reporting weights and scales the resulting lower bound on the **noise-free** discrepancy is the sum over disjoint classes of $\min_z\sum_{i\in C}w_i\,\mathrm{dist}(z,I_i)^2/s_q^2$. For each common prediction $z$, its distance to any admissible mean is at least the distance to its interval. This supplies a soft priority as well as a hard contradiction. It is not a new estimate of forecast performance.

When the covariance of a predeclared family of $M$ matched differences is known, it can be sharper to protect those differences directly. Use their own SDs and the cutoff $\Phi^{-1}(1-\alpha/(2M))$. With the independent $4\sigma$ example, the 95% lower bound on the maximum error forced at one of the two true means is $0.614\sigma$ for one prespecified comparison. After searching 100 eligible comparisons the conservative simultaneous lower bound for this gap is zero. This avoids treating the largest discovered discrepancy as though it were the only one examined. Known SD alone does not imply Gaussian tails.

The posterior for an equality violation could bound the probability that a **particular** graph is wrong from below only inside a coherent joint model where that graph necessarily implies equality and the preparation and measurement assumptions are trusted. The toy contrast prior above is not such a full graph prior. Neither proposed safeguard is active in the current clean-only constructor.

## Replay against actual fitting decisions

I checked the training records of **three disjoint 48-system panels**, each with three initial proposal repetitions per system. System IDs are local to a panel. Each count below refers to fitted assignments. They are dependent within a system. The archived library, routed and combined policies operate on the same fitting events. These are neither independent trials nor new held-out predictions.

The [audit adapter](../scripts/integration_audit/supports.py) runs the older minimal-source-set test on the current graph roles, using the same 0.01 SD half-gap tolerance. A separate [projection](../scripts/integration_audit/training.py) groups exact time prefixes. The older test agrees with the independent maximum half-gap criterion on every ancestry set checked. The aggregate and materiality calculations reproduce the corresponding stored routing quantities where available. No complete-history group in these panels has a conflicting replicate. This last control is important because the original router would otherwise need to separate replicate scatter.

### The earlier 14 of 15

These are **five previously singled-out systems in the first panel**, three repetitions apiece, after deterministic function fitting. “Cleared” here means the selected routed graph no longer forces equality on the conflicting histories. It does not certify the physical mechanism or perfect trajectories.

| First panel | Conflicts | Training NMSE floor on those fits | Exceed 0.10 | Routed to graph | Cleared |
| --- | ---: | ---: | ---: | ---: | ---: |
| s09 | 3 | 0.014974 | 0 | 3 | 3 |
| s24 | 3 | 0.050338 | 0 | 3 | 0 |
| s20 | 3 | 0.121263 | 3 | 3 | 3 |
| s30 | 2 | 0.103946 | 2 | 2 | 2 |
| s22 | 3 | 0.154476 | 3 | 3 | 0 |
| **Total** | **14** | | **8** | **14** | **8** |

The two groups of eight overlap in only five fits. The 0.10 screen would miss all three successful `s09` repairs and flag all three unresolved `s22` fits. The third `s30` fit had no such conflict. See the [original retrospective](PHASE_C_ROBUST_TRANSFER_RETROSPECTIVE.md) for the context of the five.

### All assignments

| Panel | Library pointwise | Library floor > 0.10 | Material single driver | Received graph attempts | After routing, pointwise | After simplification, pointwise |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| [First](PHASE_C_SCRATCH_TRANSFER_RESULTS.md) | 38 | 11 | 35 | 35 | 9 | 9 |
| [Second](PHASE_C_PROTECTED_FUNCTIONS_RESULTS.md) | 29 | 7 | 26 | 23 | 10 | 7 |
| [Fresh robustness panel](PHASE_C_ROBUST_TRANSFER_RESULTS.md) | 26 | 10 | 26 | 25 | 10 | 9 |
| **Across 432 assignments** | **93** | **28** | **87** | **83** | **29** | **25** |

These rows distinguish the **fixed** pointwise question from the **changing** priority question. In the first panel, three assignments entered the material category at routing with the same floor. In the second panel, three entered it at the library stage, one at routing and two at simplification without a change to their floors. As a model improves, a fixed discrepancy becomes a larger share of the error. Counting only material flags would mistake some threshold crossings for new structural defects.

Of the 25 final pointwise conflicts, **24 also passed the encoded scientific reading**. On the fresh panel 125 of 144 were marked supported, including **all nine unresolved fits**. This status means the interpreted program was covered and the fitted scorecard supported its checks. It does not mean the graph accounts for every informative intervention. Report both results.

### Could we just pick another existing fit?

The [alternatives audit](../scripts/integration_audit/alternatives.py) takes each of the 93 **initial** winners with a pointwise conflict and inspects every start already charged in both streams. These are the same assignments flagged after library fitting. Each column below requires all previous conditions on a single alternative. A job contributes at most one count per column.

| Panel | Initial conflicts | A declared alternative covers all targets | Also numerically qualified | Also active | Also formally supported | Also within initial error band |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| First | 38 | 23 | 17 | 13 | 7 | 0 |
| Second | 29 | 17 | 12 | 10 | 9 | 6 |
| Fresh | 26 | 11 | 8 | 8 | 8 | 4 |
| **Total** | **93** | **51** | **37** | **31** | **24** | **10** |

Here “active” requires a source set for each target via sampled active edges. These need not guarantee a nonzero net response. “Supported” requires the archived initial assessment grade and a covered interpretation. The descriptive band permits an increase up to the greater of 0.0001 NMSE or 5% of the initial winner's loss. We did not simulate a switch, enforce every later safeguard or apply a new selector.

Two results argue against a simple rejection policy.

* In **42** assignments, deleting every initial start with a conflict would have emptied **both** queues. Later revisions cleared the pointwise problem in **32** of those. Preserve usable incomplete seeds if the proposal engine has not yet generated a viable full-coverage graph.
* In **zero of the 93** did an already fitted cold alternative meet all of these conditions within the same descriptive band of the **final** training loss. This includes all nine unresolved jobs on the fresh panel. This is a comparison against the achieved final fit, not a theoretical restriction on these structures. An early different choice followed by its own revision or refit could still win.

### Where the fresh panel lost coverage

* **Before fitting.** The joint stream retained 32,189 candidate entries across the 144 menus after its own structural checks. Replaying the older history test flagged 4,376, including 2,845 with no gap in the existing prefit requirements list. Of the 1,440 joint structures actually nominated, 255 were flagged. These counts are per menu. They exclude positional-only proposals and can repeat the same graph across jobs.
* **At the initial fit.** Across both streams 1,258 of 5,428 charged starts failed the pointwise test. A 0.10 mean screen would flag only 484. After within-assignment reuse, 1,186 of 5,096 distinct numerical starts had a contradiction. They consumed **78,166 of 337,951** objective evaluations (23.1%). Some of these fits seeded useful repairs, so the percentage overstates the savings from skipping them.
* **Before scientific revision.** The initial winner showed a material contradiction in 26 assignments. Of these, 17 stopped at the initial decision and nine entered revision for another reason. Across the whole panel 29 revisions spent 580 starts and changed 13 winners. All 26 contradictions survived scientific revision and the function library. Good changes elsewhere can coexist with a structural gap.
* **At the router.** Of the 26, 25 got three graph starts each. Sixteen lost the contradiction. The other assignment (`s11/s0`) went down the language branch with an existing scalar addition. The compact direct link subsequently cleared its floor from 0.004003 to zero and reduced training NMSE from 0.020299 to 0.013699.
* **At simplification.** In all, 85 primary selections changed, including 71 selected cuts. A direct link was proposed in ten assignments. Backups were available in all 144. Availability says nothing about how often a backup is needed in deployment.

In 15 of 144 joint menus **no offered entry** passed the input-history check. Another two menus had passing entries below the ten-structure cut. Eight of those first 15 nevertheless reached a graph that passed after routing. A hard prefilter with no regeneration or repair would abandon useful starting points. The first repair belongs in proposal generation, before final ranking.

## Why nine fits remain

This is a **different panel** from the earlier five. Three repetitions for each of three systems produced the same stored model and coefficient vector within each system. The problem has three distinct endpoints. A repeated assignment measures workflow stability. It does not add an independent example.

In all nine assignments the primary driver (`u1`) was mandatory. The second measured schedule (`u2`) was a permitted auxiliary, never globally mandatory. The public training matches isolate it. The deterministic preference descriptors chose `u1` and no extra signal for every target in these nine. The mechanics and honest limits differ.

| Fresh system | Necessary distinction | Conflicting event pairs under the retained graph | Largest gap in target SD | Training NMSE | Lower bound | Fraction of loss forced |
| --- | --- | ---: | ---: | ---: | ---: | ---: |
| s03 | `u2` must reach `y1` | 5 | 2.167 | 0.271626 | 0.111726 | 41.1% |
| s34 | `u2` must reach `y1` | 9 | 3.676 | 0.348463 | 0.168031 | 48.2% |
| s45 | `u2` must reach `y2` while avoiding `y1` | 5 | 2.089 | 0.225604 | 0.072428 | 32.1% |

An example in each system makes the distinction visible. The time, measured starts and other forcing prefixes match within each pair. The ID, direction and time are descriptive only.

| System | Lower observation | Higher observation | Time | Matching target values at the start |
| --- | --- | --- | ---: | --- |
| s03 | train_006, 0.23302 | train_005, 0.50351 | 12.375 | 0.47092 |
| s34 | train_005, 0.19369 | train_006, 0.72954 | 9.75 | 0.47074 |
| s45 | train_007, 0.21462 | train_008, 0.59369 | 9.1875 | −0.27722 and 0.22271 |

**Proposal coverage.** Of 1,709 joint menu entries in these nine assignments, only **six** passed the history screen, and five of the six already made the shortlist. There were three passing entries out of 531 in `s03`, three out of 495 in `s34` and zero out of 683 in `s45`. None of the 1,689 algorithm-origin entries in this subset passed. Five passing entries came from initial LLM sketches and one from an edit of such a sketch. The historical origin labels `qwen` and `qwen_edit` describe slots. This experiment used GPT-OSS-120B. This is evidence for retaining proposal diversity. The initial sketches and postfit function invitations are separate mechanisms. The counts cannot estimate the causal benefit of language use.

**From proposal to a viable fit.** Seven of nine assignments had no compatible joint entry and no charged initial start covering the missing dependency. In the other two, 20 of the 332 total charged starts across the nine declared the missing path. Eighteen qualified numerically, ten had active paths at the fitted point, and six also passed the supplied reading. The best such fits reached 0.620764 and 0.643860 on `s03/s1` and `s34/s1` respectively, well behind the retained errors. Reordering the existing menu cannot suffice.

| System | What the later solver actually tried | Why the decision held |
| --- | --- | --- |
| s03 | A product of the two inputs feeding the existing hidden rate gave 0.266078. Direct addition at the output gave 0.271285. | The stronger improvement was 2.04%. It failed both the size-of-improvement hurdle and worst-event protection. |
| s34 | An interaction between the auxiliary and the hidden state in the output rate reached 0.336624. The direct link gave 0.348268. | The 3.40% improvement failed only the larger-model hurdle. Record this as a feasible smaller gain. It was not a numerical failure. |
| s45 | Two graph starts affecting the second output or its relay failed grid agreement. The later direct legal link failed too. A link to the first output reached 0.155804. | That tempting link violates the explicit prohibition and regresses a companion check. The eligible alternatives deserve numerical rechecking. Their best recorded maximum grid differences were 0.51012, 0.01392 and 0.01677 SD, against 0.01 plus a separate RMS test. |

All nine had already received graph attempts. In six, the later direct attempt repeated exactly the earlier third graph start, including coefficients, optimizer progress and all audited endpoints. This repeated 57 objective evaluations in total. The selection rules differed and should be rechecked even if the numerical result is cached. In `s45` the earlier scientific revision itself improved NMSE from 0.440635 to 0.225604, while leaving the second input invisible to the second target.

A formal prohibition applies to an indirect path too. In `s45` the first target shows only roundoff at the matched contrast. The second target shows a large difference. A globally required edge to every output, or a shortcut based on the largest raw gain, would give the wrong prescription.

## What fitting really does

The [active solver](../scripts/process_evidence/optimize.py) uses dimensionless scales, two data-informed starts for the cold graphs, RK4 sensitivities, a short windowed warm-up on eligible starts, then bounded trust-region least squares on complete trajectories. A warm start can skip the window. Each initial start has at most 108 sensitivity evaluations **including** up to ten window calls. The solver penalizes domain violations. It reviews up to two distinct feasible checkpoints with four and eight integration substeps per interval, rechecks domains and records net edge activity. Maximum and RMS differences are scaled by pooled training SD. This checks numerical agreement at sampled outputs. It proves neither continuous-time invariance nor global convergence.

**An important wiring detail.** The [loss object](../scripts/process_evidence/loss.py) accepts four projections per matched recovery contrast. The [ordinary caller](../scripts/verification_feedback/solver.py), [function or warm route caller](../scripts/function_revision/optimize.py), and [compact caller](../scripts/robust_transfer/solver.py) all pass `[]` for those projections. The recorded successful initial and scientific revision fits had no nonzero landmark term. Distinct-design response comparisons can rank a proposal. The [late vetoes](../scripts/function_revision/audit.py) can protect an earlier response. Neither fact makes that contrast part of the nonlinear objective. Likewise, calling `joint_fitting.recovery.assess` audits one point. It does not run that module's full two-attempt recovery policy.

| Cold numerical work, before first selection | First panel | Second panel | Fresh panel |
| --- | ---: | ---: | ---: |
| Distinct starts within jobs, all with window warm-up | 5,224 | 5,106 | 5,096 |
| Qualified after checkpoint review | 3,795 | 3,639 | 3,672 |
| Qualified only via second reviewed point | 25 | 23 | 30 |
| Full solve reached its evaluation cap | 1,618 | 1,579 | 1,570 |
| Of those, still qualified | 1,186 | 1,222 | 1,129 |
| At least one checkpoint with grid disagreement | 101 | 213 | 196 |
| Structures with two qualified starts | 1,735 | 1,657 | 1,655 |
| Of those, materially different losses | 301 | 277 | 254 |
| Initial winners without a qualified second start | 16 | 20 | 20 |
| Initial winners with two materially different losses | 48 | 22 | 20 |
| Initial winners matched only to capped endpoints | 45 | 29 | 33 |
| Initial winners with any of these three warnings, out of 144 | 73 | 59 | 55 |

The spread flag here means an absolute loss gap above $\max(10^{-4},0.05L_{\rm better})$. It is descriptive and is not used to select a model. Different losses suggest sensitivity to initialization. Similar losses can hide distinct parameters, trajectories or a shared local basin. A cap alone does not prove a bad fit.

In the fresh panel, the 5,096 starts form 2,548 two-start comparisons. In 362 only one qualified and in 531 neither qualified. The initial phase spent 337,951 sensitivity evaluations, of which 287,074 were whole-trajectory calls. The 580 scientific revision starts spent 43,140 more, with 440 qualifying. The 75 later graph starts used 3,581 calls and the 432 compact starts used 13,920. These component counts exclude function search, some restarts, scoring, integration checks, language calls and backups. Do not add them as the total cost of the pipeline.

The initial numerics on **all nine** difficult assignments had two agreeing qualified starts and an uncapped winner. Yet the selected graph could not represent the matched differences. In `s45` the later scientific revision **did** replace that initial winner. This replacement hit its cap and lacked a qualified partner in all three repetitions. It needs both a legal structural change and a numerical check. A successful start at one stage cannot certify a later fit.

### What to carry forward

| Earlier work | Current use | Disposition |
| --- | --- | --- |
| Necessary source sets, graph bounds, order and change-point tests | Selected order screens and late equal-history checks only | Bring the sound, assumption-checked parts to both proposal streams. Carry a reason and a proposed response to the selector. |
| Rare interventions, event normalization, response and landmark fits | Pooled scales with event balancing, some protections after fitting | Compare a separate protected contrast objective against ordinary fitting. Keep the reporting scale unchanged. Do not automatically amplify low-variance or noisy curves. |
| Two-start diagnostics, adaptive mesh and continuation | Two starts and two-grid veto, limited restarts | Make disagreement actionable and refine failed checkpoints before trying different equations. Treat rechecking and refitting as different operations. |
| Gain projection, isolated blocks, exact linear propagation and multiple shooting | Separate solvers under specific mathematical contracts | Use only after an eligibility proof and a matched test. Generalizing every graph to those representations at once would change the experiment. |
| Formal uncertainty, alternative graphs and sensor evidence | Largely downstream of this discovery route | Keep assessment separate from selection. Control search multiplicity before quoting a probability. |
| LLM proposals and local function extensions | Initial sketches and conditional new functions in the combined route | Preserve both. A known missing information path should drive graph editing first. Test whether the resulting rate still needs a new functional family. |

**Next decision.** First integrate a common record of which histories a model must distinguish, with both a prefit consumer and a final reviewer. Then compare graph localization, numerical recovery and their combination at fixed budgets. The [plan](PHASE_C_INTEGRATION_PLAN.md) specifies what would count as a repair, including how to treat a valid smaller improvement that misses the current promotion threshold.
