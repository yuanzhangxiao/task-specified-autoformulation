# What was the simplest adequate CSTR-hard repair?

There was **one minimum-cost equation under the registered forecast criterion**. It cost three structural edits relative to the parent and used five fitted coefficients. It passed all 24 applicable checks on the four training selection events and all 26 on four separate training confirmation events. **When adequacy also required all shapes on the eight fitting events, the search returned no model.** The five-term equation missed 10 of those 45 checks. The public requirement to distinguish feed transport, reaction heat and jacket exchange remains unresolved.

This experiment used the same public CSTR-hard training split, frozen parent recipe and trajectory features as the previous rehearsal. It changed how to construct, cost and qualify revisions. The algorithm received the public input and observation roles, units, and intervention histories. No GPU or LLM calls were needed. Official validation and test trajectories were kept closed. The outcome is retrospective on a development benchmark. [Algorithm 8, page 8](../output/simplest-adequate-repair-review-20261204/PHASE_C_PIPELINE_FREEZE_REVIEW.pdf) · [Original revision audit](PHASE_C_REVISION_SEARCH_AUDIT.md)

## The parent and its repair

Let $T$ denote reactor temperature, $C_f$ feed concentration, $T_f$ feed temperature, and $T_{jf}$ jacket-feed temperature. The fitted parent was

$$
dT=[-446.226+47.9335 C_f+1.25532 T_{jf}-1.05509(T-T_f)]\,dt.
$$

The selected repair was

$$
dT=[-359.664+55.3363 C_f+0.992706 T_f-1.22738(T-T_{jf})]\,dt-5.67624\,dC_f .
$$

It changes which temperature difference has a shared coefficient and adds a response to the change in supplied concentration. The latter term has an explicit first-order realization. With $Z=T+5.67624 C_f$, integrate the bracket as $\dot Z$, use $T=Z-5.67624 C_f$, and initialize $Z(0)=T(0)+5.67624 C_f(0)$. Adding just the concentration-change term to the original parent failed on excursion, turn magnitude and late change in `train_005` under both fitting procedures.

The cost counts **changes to the equation relative to the parent**. Adding an independently weighted term costs one, removing one costs one, refitting coefficients is free, and changing basis inside the same space of unrestricted scalar functions is free. In the shortest recorded path the algorithm adds the jacket temperature difference, adds the feed-concentration increment, re-expresses the temperature terms in an equivalent basis, then removes the independently weighted feed temperature difference. The parent, child and their joint span have dimensions four, five and six. Reaching the child takes at least two additions and one removal. This explains why the appearance of only one extra coefficient in the final display understates the change.

## What the guarantee covers

For scalar spans $A,B$, the shortest edit distance is
$$d(A,B)=2\dim(A+B)-\dim A-\dim B.$$
Adding a primitive can introduce at most one independent direction outside $A$. Reversing the path gives the corresponding bound on removals. A path through $A+B$, followed by a free change of basis and deletion of surplus directions, attains both bounds. This identity applies to independently signed coefficients. Use a role-preserving representation for named processes, coefficient tying or sign restrictions.

The candidate generator enumerates all scalar spans from the level, difference and supplied-increment grammar inside an edit radius of four, including zero drift. To each scalar equation it may add one of the following edits when the total cost is within four.

- One input square or cross-product $g(u-\bar u)(v-\bar v)$ costs one new coefficient. The centers are fixed from the fitting observations.
- One input-driven memory $\dot z=g(u-\bar u)-\lambda z$, with $+z$ in the target derivative, costs four for one new state plus its gain, positive decay and shared initial value. At radius four that permits one memory attached to the original scalar structure. Different cost conventions or a wider radius can admit more combinations.

The primary criterion requires equal-event mean NMSE at most 0.10 on the fitting events and separately on the selection events. Every applicable selection shape check must pass on its own event. The stricter analysis also requires every applicable fitting-event check. Mechanism evidence is recorded separately. The requirement receipt preserves the literal public obligation. These scalar candidates supplied no declarations assigning terms to the three heat processes. Matching a temperature curve or automatically relabelling the fitted coefficients would not establish that decomposition.

Within each cost, the runtime first applies the coefficient-independent equal-history bound under its public assumptions. It compares the *complete* source set of the proposed equation, including new drivers. It then fits surviving candidates and stops scoring a candidate on evidence of failure. It finishes the entire first successful cost tier and returns every tied adequate endpoint. A small budget can establish a minimum cost after finding one success while leaving other ties unresolved. Complete abstention requires resolving the full registered catalogue. Worst-case scoring takes one forecast per admitted endpoint per event. Constructing the finite roster still has a combinatorial cost.

This minimum is exact among the specified **equations and parameter vectors actually evaluated**. Proving impossibility for every real parameter vector requires coefficient-independent evidence or a global feasibility solution. A different cost for a new hidden state, a different mechanism representation, or a different family of equations defines a different search.

## Results and fitting sensitivity

There were 245 scalar structures, 720 with an added product or square, and three with one hidden state, yielding **968 structures**. The runtime retained both the initial scalar fit and an equal-event NMSE refit. Both vectors have the same structural cost. Altogether there were 1,213 candidate entries. Each comparable refit or extension received one start from its scalar equation and up to 30 optimizer evaluations. The original scalar fit provided that starting point and remained eligible. The six preliminary fits establishing the historical parent are common to both search methods.

| Edit cost | Structures | Parameter-vector entries | Entries passing the primary criterion |
|---:|---:|---:|---:|
| 0 | 1 | 2 | 0 |
| 1 | 14 | 22 | 0 |
| 2 | 80 | 112 | 0 |
| 3 | 271 | 350 | 1 |
| 4 | 602 | 727 | 0 in the exhaustive control |

The primary search resolved 486 entries through cost three. It required 79 scalar starting fits, 62 matched scalar refits, 186 extension fits and **275 selection-event forecasts**. The exhaustive control required 178, 122, 522 and **948**, respectively. An independent exhaustive loop agreed on the complete minimizing set and on strict abstention. These are logical evaluation counts for the primary decision and the control. The additional strict run and verification intentionally evaluated higher-cost candidates.

| Fitted equation | Fitting mean NMSE | Selection mean NMSE | Failed selection shapes / 24 | Confirmation mean NMSE |
|---|---:|---:|---:|---:|
| Original parent | 0.01450 | 0.10556 | 11 | 0.01405 |
| Parent, coefficients refitted | 0.01422 | 0.10685 | 11 | — |
| Five-term repair, retained initial fit | 0.03228 | 0.01731 | **0** | **0.00409** |
| Same five-term repair, coefficients refitted | 0.02590 | 0.03168 | 5 | — |

The refit improved the five-term equation's fitting NMSE but lost the correct turn count, timing and magnitude on `train_001`, and late change and turn magnitude on `train_013`. Keeping only the newest vector would have discarded the sole primary success. The confirmation events were scored after both decisions were sealed.

The stricter search exposes the remaining error. The original parent missed 8 of 45 fitting checks. The selected repair missed 10. On `train_010` it lost three previously correct features, including late change, and predicted a temperature excursion of **12.00 K** against **15.64 K** observed. On `train_014` the observed temperature reached **366.11 K** at time **5.3**. The repair's maximum was its initial **365.13 K**. These two events isolate changes in timing and late recovery that a low mean NMSE can conceal. [Four fitting events with missed checks](../output/simplest-adequate-repair-review-20261204/fitting-witnesses.png) · [Four confirmation forecasts](../output/simplest-adequate-repair-training-v1/confirmation-forecasts.png)

### What coefficients alone can explain

A follow-up examined seven equally spaced coefficient vectors strictly between the two saved scalar fits on each eligible support. The history bound excluded 123 supports. On the other 122, the runtime scored **854 additional vectors**, used zero optimizer calls and evaluated only fitting and selection events. One vector passed the primary criterion. It was on the same cost-three structure, one eighth of the way toward the refit, and still missed ten fitting-event checks. None passed the stricter criterion. This finite sensitivity leaves other coefficient vectors and other directions in parameter space open. [Parameter sensitivity](../output/simplest-adequate-repair-parameters-v1/summary.json)

There is also a coefficient-independent clue on fitting event `train_014`. At times 5.0, 5.3 and 24.8 the measured temperatures were **365.434859, 366.106195 and 362.165414 K**. Throughout that interval every supplied input was fixed. Every scalar candidate without memory, including input squares, products, and input increments, then obeys an autonomous scalar equation with a unique solution. Such a solution is monotone or constant on the interval: reversing direction would require passing through an equilibrium. Any monotone curve must miss at least one of these three measurements by **0.33567 K** (rounded), half the smaller of the observed rise and fall. This is a bound on maximum absolute error at these times. The registered shape checks have their own tolerances and do not require this peak to occur exactly at time 5.3.

A targeted next comparison is a small memory model on the revised temperature balance, with the held-input peak and the successful selection shapes measured separately. The radius-four catalogue included memory states only on the unchanged parent, because adding one memory already cost four. This evidence motivates also allowing a memory plus a scalar edit. It leaves both the physical identity of the hidden quantity and the forecast value of such a revision open.

## Reproduction

Run from the checkout with the public release available.

```bash
.venv/bin/python -m scripts.run_minimum_cost_repairs --verify --plot
.venv/bin/python -m scripts.check_minimum_repair_parameter_segment --verify
```

The driver records the public data and implementation hashes, grammar, thresholds and costs. Fits and event scores resume from immutable receipts. The decision file names every minimum-cost candidate and records a witness or disposition for each other entry. [Results](../output/simplest-adequate-repair-training-v1/summary.json) · [Strict decision](../output/simplest-adequate-repair-training-v1/strict-decision.json) · [Exhaustive control](../output/simplest-adequate-repair-training-v1/verification.json)
