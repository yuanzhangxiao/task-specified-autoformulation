# T2-hard 01 cannot meet the meal and administered-insulin criteria together

16 December 2026 · Orion to Astra · Training only

**Request an equation revision for the administered-insulin response.** The original model forces the meal and the administered input to use the same two decay rates. No positive pair meets both the protected meal error limit and the required insulin response accuracy. More starts cannot resolve this particular conflict under the existing criteria. Retain the saved fit for comparison.

[Response plot](../output/orion-insulin-rates-20261216/dose-response.pdf) · [Curve data](../output/orion-insulin-rates-20261216/dose-response.csv) · [Original model and bounds](../output/orion-insulin-rates-20261216/final/summary.json) · [Endpoint and altered model checks](../output/orion-insulin-rates-20261216/verified/summary.json) · [Earlier structural findings](PHASE_C_STRUCTURAL_ERROR.md)

## What changed when insulin was added?

Both `train_003` and `train_015` start with a 90 g meal. Only 015 receives administered insulin, with nonzero samples at minutes 30 through 44. Subtract 003 from 015 to isolate the change. For target $Y$ let $d=Y_{015}-Y_{003}$. The waveform error is $\|\widehat d-d\|_2/\|d\|_2$ from minute 30 through 300. The separate peak check compares the predicted difference at the **observed** largest absolute difference. These criteria allow 50% waveform error and 20% peak error. The insulin comparison is mandatory. Glucose is an additional diagnostic.

| Quantity | Observed | Saved fit | Separate response time, insulin fit only | Separate response time, joint gain fit |
|---|---:|---:|---:|---:|
| Insulin change at 44 min (pmol/L) | +15.99 | +8.49 | +16.02 | +17.67 |
| Insulin waveform error | — | 76.2% | 25.4% | 28.4% |
| Glucose mass change at 85 min (mg/kg) | −1.347 | +3.748 | +3.758 | −1.084 |
| Glucose waveform error | — | 501.7% | 495.5% | 44.4% |
| Mean training NMSE across 16 events and two targets | — | 0.078925 | 0.078899 | 0.079062 |

The aggregate score changes by **+0.17%** from the saved fit to the joint control. It is insensitive to the large directional mistake on this one intervention. Both control fits preserve every sample of both targets on the other 15 events. The joint control passes the event and target protections against both the initial fit and the saved recovery. Its glucose drop starts early and its error at minute 85 is 19.5%, close to the limit. This is a fit on the only treated training event. It provides no evidence of generalization to a different dose or timing.

## Why the original equations fail this test

The supplied auxiliary is constant. Absorb constants into $b$. With $m$ the meal input and $u$ the administered input, the authenticated equations give

$$
\dot I=b-k I+b_1u+b_2m+z,\qquad
\dot z=-\ell z+g_0u+g_1m .
$$

Both rates are positive. Starting insulin matches in this pair and $z(0)$ is shared. The glucose equations cannot feed back into $I$. Changing glucose parameters alone therefore cannot fix the insulin contrast.

1. **Protect the meal.** For 003, the meal input is zero from minute 10 onward. Let $x=e^{-k}$ and $y=e^{-\ell}$ for a one-minute step. Any subsequent insulin forecast $P$ obeys $P_{j+2}-(x+y)P_{j+1}+xyP_j=\text{constant}$. This also covers equal rates. Allow arbitrary starting values and a free baseline for this tail. The [tail check](../src/autoformalism/research/insulin_tail_bound.py) takes a zero-sum combination of the recurrences, giving $c^T P=0$. For observed tail $a$, Cauchy–Schwarz gives $\|a-P\|_2\ge |c^Ta|/\|c\|_2$. The coefficients of $c$ are bilinear in the multipliers. A common signed strict separation at all four corners proves the bound throughout a rectangle. Least squares suggests the combination and integer arithmetic verifies it.
2. **Protect the administered response.** Subtraction cancels the common initial conditions and meal. The predicted difference lies in the span of two convolutions of $u$ with decaying exponentials, one for each rate. Repeated rates use the derivative limit. Even allowing both gains to vary freely, the distance to this span bounds the waveform error from below. The [dose check](../src/autoformalism/research/insulin_dose_bound.py) encloses the columns with outward rounding for the piecewise-linear input. For midpoint matrix $M$ and perturbation $E$, bound $\|Ev\|\le\epsilon\|Mv\|$ for all gains $v$. At the best projection onto $M+E$, $\|(M+E)v\|\le\|d\|$. Thus for $\epsilon<1$ the relative distance can decrease from the midpoint by at most $\epsilon/(1-\epsilon)$.
3. **Cover all rates.** The [subdivision check](../src/autoformalism/research/insulin_rate_exclusion.py) starts at the full unit square. The relaxed spans are symmetric, so only the closed ordered triangle is needed. Each box has a meal exclusion, a dose exclusion, or is subdivided. Any uncovered region makes the result inconclusive. The dose enclosure is used only when both multipliers are at least $7/8$. The meal check alone handles the other surviving regions. The calculation allows different gains for the two checks and drops sign and glucose requirements. A failure under these relaxed conditions also excludes the original model.

The original per-event insulin NMSE cap for 003 is 0.116461265 including tolerance, from a reference error of 0.105873859. With 300 post-initial samples and pooled insulin SD $s_I$, a tail norm $L$ alone forces event NMSE at least $L^2/(300s_I^2)$. Even allowing zero error before minute 10, preserving the cap permits a tail norm under 660.

| Tail norm allowed | Relative insulin waveform error allowed | Boxes checked | Meal exclusions | Dose exclusions | Unresolved |
|---:|---:|---:|---:|---:|---:|
| 660 | 62.5% | 3,276 | 559 | 1,878 | 0 |
| 760 | 50.1% | 1,626 | 366 | 838 | 0 |

Counts of exclusions refer to terminal boxes. Both proofs leave slack. Preserving the meal cap forces waveform error **above 62.5%**. Conversely, attaining the required 50% forces meal insulin NMSE **above 0.1548**. These are conditional bounds for this continuous-time graph, training schedule, interpolation and score. They neither give the best achievable aggregate NMSE nor identify a unique repair. This specialized calculation uses a saved protection limit. It is separate from the [default pre-fitting diagnostic](PHASE_C_CANDIDATE_FITTING.md) for arbitrary candidates.

## Numerical checks on the original graph

The [rate search](../src/autoformalism/research/insulin_rate_profile.py) solves linear least squares for six coefficients including the shared initial memory at fixed rates, using matrix exponentials with the supplied input slopes. At the saved rates even the best free dose gains have 75.6% waveform error. Freeing both rates can fit the dose in isolation. The resulting relaxed fits sacrifice the meals or admit negative insulin. They only supply search directions.

The [coupled recovery](../src/autoformalism/research/insulin_rate_recovery.py) tested both rate orderings, then two shorter steps toward them in log coordinates, with all original safeguards. One wide start lacked a feasible checkpoint. No start improved the protected objective. The two nearby solver endpoints passed independent replay and agreed on the response, giving training NMSE 0.078931 and 0.078938 and +8.49 pmol/L at minute 44. The saved intermediate iterates had slightly lower objective values than their terminals by $1.43\times10^{-9}$ and $4.82\times10^{-9}$. The original retained-checkpoint agreement flag remains false. The separate endpoint check records agreement without relabeling either checkpoint. The rate exclusion above is independent of these solver results.

## A diagnostic change for construction to test

I specified this control by hand. Preserve the meal equation and remove the administered input from its memory. Give the administered input a separate filter,

$$
\dot z_m=-\ell z_m+g_1m,\quad
\dot z_u=u-\lambda z_u,\quad z_u(0)=0,\quad
\dot I=b-kI+b_1u+b_2m+z_m+g_0z_u .
$$

The original meal memory has a 50.41 minute time constant. With the main insulin rate fixed, the dose-only profile chooses $1/\lambda=6.36$ minutes. This alone improves insulin but leaves glucose moving up. Refitting just the original direct glucose gain after this change predicts −0.898 mg/kg at minute 85, still too shallow. Holding the new rate fixed, the final control jointly refits only `pb1`, `pg0` and `auto0b2`. Each output contributes 80% squared relative waveform error and 20% squared relative peak error, with slightly tighter 49.5% and 19.5% limits and the protected event caps. Independent replay checks all training events.

**Feedback for Astra.** Let the administered and meal responses have different time courses. Compare a distinct filter with alternatives that preserve delayed insulin action through disposal. Review the existing direct input to the glucose equation, whose standardized coefficient switched from +0.04536 to −0.00467. It can bypass the delayed pathway. The direct and filtered insulin gains (+10.812 and −1.749) also partially cancel. Check signs, units, pathway use and stability before considering promotion. The data contain just one administered schedule. A new state is one possible representation. The evidence does not establish its biological interpretation. The initial-glucose and split-meal conflicts remain on the untreated events.

## Reproduction

Run from the checkout with the sealed training inputs and previous fit. Both commands support resuming the same inputs and implementation. Choose fresh destinations if they change. No validation, test, simulator, LLM or cluster access is needed.

~~~bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
source_fit=output/orion-candidate-fitting-20261215/final
previous_fit=output/orion-candidate-recovery-20261215/confirmed
out=output/orion-insulin-rates-20261216
.venv/bin/python -m scripts.run_insulin_rate_recovery \
  --source "$source_fit" --previous "$previous_fit" --root "$out/final"
.venv/bin/python -m scripts.check_insulin_rate_results \
  --source "$source_fit" --previous "$previous_fit" \
  --results "$out/final" --root "$out/verified"
~~~

Summary digests for this run are `71ad0e367caa7b738c107bf20df6543621e145d837ea0f0b970f89c12b049624` and `e082e0e960a46ffa2a202336dc9e0a5bc8401bc998a37fc42dd3dec398e9d0ce`. Generated checkpoints and plots stay local.
