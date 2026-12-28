# When can a hidden state receive a physical interpretation?

28 December 2026 · [Frozen revision](PHASE_C_VERIFICATION_REVISION_FREEZE.md) · [Design](PHASE_C_PHYSICAL_EVIDENCE_PLAN.md) · [Follow-ups](PHASE_C_PHYSICAL_EVIDENCE_FOLLOWUP.md) · [Derivations](PHASE_C_PHYSICAL_EVIDENCE_THEORY.md)

**Recommendation.** Give the user separate answers about the mathematical role, the measured quantity and the causal pathway. Name the alternatives and the conditions on which the answer rests. Four of the six states with a documented sensor link tracked their measurements over the full grid. Once we included growth rates derived from public observations, none ruled out all the tested representations at both sampling resolutions. Two representations can describe the same physical process. A different unmeasured variable with the same trajectory could also drive the output.

The [revision mechanism](../scripts/model_discovery/pipeline.py) is frozen at `phase-c-verification-revision-v1`. The [new code](../scripts/physical_evidence/) runs downstream. It cannot change a forecast. We reused familiar development systems, locked decisions, public training trajectories and separately archived simulator channels. The archive was known to the investigators. This is a retrospective assessment. We ran no new LLM searches, ODE fits or validation or test evaluations. Fitting an observation map below only converts a frozen coordinate into the units of a measurement.

## How to reach a decision

1. **Check the role.** Find the participant that actually implements the mathematical requirement in the fitted equations. Require a unique, independently specified link between the role and the sensor. Keep an unlinked or ambiguous interpretation open. A physical name alone supplies no evidence.
2. **Specify the measurement.** Declare which conditions and times the statement covers, how the sensor observes a state, the scientifically meaningful error tolerance, the instrument noise and any persistent bias allowance. Specify the rival explanations. Use independent pilot measurements for calibration and planning.
3. **Ask two questions about the same response.** Can a single calibration of the proposed state approximate the sensor? Can any prespecified rival do so too? Denote the best RMS errors by $d_T$ and $d_R$, respectively, and the tolerance by $\tau$. With zero bias the stronger event is $E=\{d_T<\tau<d_R\}$. If a rival also fits, the state can still be an excellent measurement proxy. We cannot claim the measurement distinguishes it.
4. **Decide what to collect.** On a proposed design, bound the number of independent readings for the desired power. If only pilot information is available, also average over plausible means satisfying $E$. Pick one budget in advance. If the true mean violates a clause, collecting extra replicas of the same positions cannot turn the clause into a true one.
5. **Assess.** For a known clean mean, compute the distances directly. For noisy readings, require both a lower posterior probability of at least 0.95 and rejection of the composite null that at least one clause fails. Otherwise return unresolved, with the measured discrepancies, competing explanations and uncertainty. Retain the forecasts.
6. **For a causal claim**, ask which observations or interventions would differ between hypotheses that agree on the measurement. Keep the causal role open if none is credible. Physical participation requires a separate experiment or a defensible restriction on the alternative mechanisms.

The [proofs](PHASE_C_PHYSICAL_EVIDENCE_THEORY.md) give the joint posterior bounds, exact worst-case sensitivity to arbitrary prior mass on response means, false endorsement control, necessary and sufficient integer counts, a limit on extrapolation from sparse observations and the cost of distinguishing causal alternatives. The posterior is conditional on the frozen model, the calibration class and sensor assumptions. It is not the posterior probability of the entire ODE or of a physical name.

## What the nine systems showed

All nine hybrid forecasts passed their executable mathematical checks. Six had an unambiguous physical measurement question. A7 had no single binding internal participant for this test. For A8 and chemotaxis an extra trajectory existed but its record lacked an independent citation linking it to the required participant. Even a striking correlation would be exploratory in that situation.

Four of 16 training schedules provided three pilot readings each. Call their population standard deviation $S$. On each remaining schedule we measured at two times chosen before consuming the assessment readings, using the minimum separation of the frozen state from its nearest rival. The full grid uses 601 times on each of the same twelve schedules. It includes the sampled positions, so it is a coverage check on the original question. The unit is the same everywhere below. The illustrative tolerance was $0.10S$. It was a study choice shared by all systems.

### Strongest supported claim

Apply the same checks to increasingly demanding claims. Each row keeps every preceding requirement. Stop at the first unresolved comparison, keeping any weaker claim that passed. The columns give counts of the six linked states on clean training measurements. Agreement in both columns is a robustness check since the measurements overlap.

| Claim | At 24 positions | At 7,212 positions | Both |
|---|---:|---:|---:|
| Tracks the measurement within tolerance and a constant cannot | 5 | 4 | 4 |
| Also rules out the other fitted states and a linear model of current observations and time | 5 | 4 | 4 |
| Also rules out a quadratic model and a linear model with one previous sample | 2 | 3 | 1 |
| Also rules out one-step changes per unit time and eligible log rates | 1 | 2 | 0 |

The last row retains F6P at the selected times, and chlorite and Y on the grid. We calculate a separate rival for each public signal, using a log rate only when the signal keeps one strict sign. A calculated feature has no independent likelihood. The same sequence applies to every system. These follow-ups were prompted by earlier results. The error guarantee in [Section 7](PHASE_C_PHYSICAL_EVIDENCE_THEORY.md#7-how-much-can-one-experiment-endorse) applies to a future fixed sequence, and does not cover choosing the comparisons after seeing the sensor data.

**Why the final level matters.** In the laser, the equation $\dot y=(a+bz)y$ relates the growth rate of photon number $y$ to the hidden state $z$. With a common calibration, the backward difference of $\log y$ per unit time approximates the measured inversion to $0.0564S$ at the selected times and $0.08325S$ on the grid. Both pass the $0.10S$ tolerance. The fitted state was far more accurate, with grid error below $0.00001S$. When we fixed the calibration using the pilot, growth error rose to $0.15742S$ on the grid and state error remained below $0.00001S$. The growth calculation also requires the photon counts during the forecast. The ODE forecasts from its inputs and initial values. We can support the physical interpretation as a useful measured proxy while withholding any claim of unique representation or causal participation.

### Original comparison and first extension, before rates

| Additional sensor | State, 24 positions | Best original rival | Best expanded rival | State, 7,212 positions | Best expanded rival on grid | Pilot map applied to grid |
|---|---:|---:|---:|---:|---:|---:|
| A1 F6P | 0.0538 | 0.4015 | 0.1787 | **0.1031** | 0.1921 | 0.1126 |
| A2 chlorite | <0.000001 | 0.2467 | **0.0500** | <0.000001 | 0.1034 | <0.000001 |
| A3 phase | 0.00062 | 0.3388 | **0.0226** | 0.00080 | **0.0387** | 0.00128 |
| A4 oxygen | **0.3826** | 1.0433 | 0.3948 | **0.3325** | 0.7307 | 0.3699 |
| A5 Y | 0.0264 | 0.1266 | **0.0248** | 0.0302 | 0.1471 | 0.0407 |
| A6 laser inversion | <0.000001 | 1.5618 | 0.3565 | <0.000001 | 0.4696 | <0.000001 |

Bold entries identify failed clauses. Each column except the last allows one offset and gain per state, shared across **all** events in that comparison. The gain can have either sign. An unverified orientation, absolute zero or nonlinear instrument response needs its own claim. The last column instead fixes the sensor map from the 12 pilot readings. Even excellent transfer establishes only agreement in the measured conditions.

**Fidelity.** Five proposed states met tolerance at the two chosen times. Four did so over the grid. The largest F6P miss was 22.5% into `train_13`. The original samples were at 30% and 90%. The oxygen state occupies the correct shared-consumption role but misses the measured response substantially. Its best grid error is 3.33 times the tolerance. A subset of 780 clean readings already exhausts its entire grid error budget, even giving it perfect readings elsewhere.

**Specificity.** The primary alternatives were each distinct fitted participant retained for the same role and a linear combination of all current public signals and the clock, including an intercept. Five of six states beat this test at the selected times and four on the grid. A prespecified follow-up added a quadratic proxy with all pair products and an alternative linear proxy with one previous reading of each public channel. The previous reading resets at the start of every event. Only F6P and inversion now passed on the panel. Only chlorite, Y and inversion passed on the grid. At this step inversion alone passed at both resolutions. The subsequent log-rate comparison above removed that distinction. The chlorite rival's grid error of 0.10345 is close to the boundary.

This checks the existence of a calibration, including one that is hard to estimate. For example, the history proxy for phase can reach 0.03875 on the full grid, but the same proxy calibrated from the pilot transfers at 0.70447. The phase state itself transfers at 0.00128. The comparison supports the practical value of that state without claiming an exclusive physical interpretation. A one-step history can also encode the dynamics through the change in an observed variable. Its existence does not imply that the physical state does not exist.

**Sensitivity to the tolerance.** For a clean mean the tolerance must exceed the largest state error and fall below the smallest rival error to pass at both resolutions. This comparison permits recalibration between resolutions. Before adding rates, for inversion the interval extends from about $3\times10^{-9}S$ up to $0.3565S$. F6P misses the declared tolerance by only $0.00312S$ on the grid. In contrast no tolerance can make Y distinct at both resolutions. The rival at selected times is already more accurate than the proposed state. The report gives all intervals with the original rule kept fixed. These are sensitivity calculations on clean data, separate from the confidence limits for noisy data.

**Changing times.** We reran the same algorithm with all the rivals in the design. It ranked all ten pairs of allowed time fractions without opening the sensor data. Reselecting two times or using all five fractions still left only two distinctive matches. The first strategy increased the expected distance from Y to its nearest rival from 0.0257 to 0.0425, still short of 0.10. The five common times missed distinctions visible elsewhere on the full grid. More observations at those exact times would not address that problem.

## How many readings?

The sensors in the archive were clean. To study budgets we modeled independent Gaussian errors of known standard deviation $0.10S$ on each **future** reading. We conditioned on 12 clean pilot readings. For a given candidate mean we require at least 90% probability of endorsing the measurement event. The prior on means includes departures from each fitted prediction, broad discrepancy, and a range of weights on the proposed state. The primary decision must pass at every weighting. We also studied the stricter decision that must withstand up to 1% of prior mass placed arbitrarily on response means with the same likelihood.

**Tracking alone costs less for Y.** With a constant as the sole rival, the minimum at the archived mean is two repeats at each of 24 positions for chlorite, phase, Y and inversion (60 total readings including the pilot), and four for F6P (108 total). Oxygen fails even with clean data. To distinguish Y from the original alternatives requires nine repeats (228 total). A quadratic rival then comes within tolerance at those positions. Additional repeats there cannot establish that this rival fails.

We also tested how often the procedure would endorse each claim at the budgets planned using the pilot alone. We simulated 16,384 experiments per linked state, using exactly the same readings at all levels within each experiment. For Y, eight repeats gave 100% for tracking, 85.45% for the original comparison and zero endorsements against the quadratic alternative. The 86.10% estimate below uses independent draws. For inversion at four repeats, all simulations passed the first three claims and none passed the rate comparison. These are sampling frequencies, distinct from the posterior probabilities calculated for any one draw.

The table below retains the **original** comparison in the middle columns. The last column adds products and one previous sample, before including rates.

| Sensor | Pilot-only design, average over valid means | Primary minimum at archived mean | Total readings including pilot | With 1% outside mass | Expanded rivals, same 24 positions |
|---|---:|---:|---:|---:|---:|
| F6P | 4 | 4 | 108 | 28 | 4 |
| Chlorite | 4 | 2 | 60 | 6 | A rival fits |
| Phase | 4 | 2 | 60 | 6 | A rival fits |
| Oxygen | 4 | No | — | No | State misses |
| Y | 8 | 9 | 228 | 62–63 | A rival fits |
| Inversion | 4 | 2 | 60 | 6 | 2 |

Counts except the total are **independent repetitions per event and time**. The total column is $12+24r$ for the primary minimum. It does not budget for measuring the public trajectories or for a laboratory run. Counts are for those exact positions. They do not buy a claim about all times or causation. The last column adds the new restrictions to the tested event with the primary prior on means unchanged. It has no arbitrary outside mass.

* **Planning with limited information.** The first count column uses only the archived pilot, fitted traces and public signals. It is the first of 1, 2, 4, 8, 16, 32 and 64 whose simultaneous numerical lower bound reaches 90% across the stated priors. The planner conditions on the claim being true. It can therefore suggest four repeats for oxygen even though the actual oxygen response violates the claim. At the middle weighting, the joint event itself has prior probability about 25%. Under that prior the estimated unconditional chance of endorsement for the five four-repeat plans is about 24%, despite high detection conditional on a valid mean. This probability reflects the assumed distribution of discrepancies.
* **Planning with a specified mean.** The primary counts use analytical upper and lower power bounds at every candidate integer, conditional on the clean measurements being the true means. The brackets meet for all five feasible cases. The planned Y budget of eight gives 86.10% in fresh simulations and nine gives 90.37%. Sampling just one time gives a Y bracket of 37–41 repeats for 12 positions. Sampling four gives six repeats for 48 positions. These designs cover different parts of the trajectory.
* **Outside-mass sensitivity.** The fourth count column uses analytical bounds supplemented by controlled Monte Carlo integration. Sixty-three repeats suffice for Y. The interval at 62 still straddles the goal after a separate 2,097,152-draw check (89.8673% to 90.0040%). Keep the bracket. The combined allowance for Monte Carlo error in the two outside-mass integrations is at most 0.011. The additional mass protects against omitted response distributions. It does not protect against the wrong instrument law, an extra rival satisfying the same claim, or an unmodeled causal copy.
* **Error control.** Each original question uses level $0.05/9$. Under the assumed measurement law the probability of any false measurement endorsement across those fixed questions is at most 5%, even if the prior is wrong. This guarantee concerns one predetermined budget per question. The curves and sensitivity designs are distinct experiments. Repeated favorable stopping would require a different analysis.

### When a probability can mislead

At a simulated rival boundary, the posterior check alone passed 4,444 of 16,384 experiments. Both checks passed 90 (0.55%). When repetitions had correlation 0.25, the two checks together passed 55 times (0.34%) if we modeled the dependence and 6,244 times (38.11%) if we ignored it. A known SD alone is not enough. The observation protocol must spell out which errors are shared. Reusing a recorded value provides zero new information.

A separate control generated 32,768 experiments from each of three specified priors. At the middle weighting the mean posterior was 0.24693 and the event frequency was 0.24673. The mean squared probability error fell from 0.18587 to 0.00340. The calculation assumes that the working distribution generated the data. A real sensor would require an independent check of that assumption.

## What would settle a causal hypothesis?

Consider three zero-start systems. Each has the same response of $y$ to every applied input $u$.

| Hypothesis | Hidden dynamics | Output |
|---|---|---|
| Driver | $\dot z=u-z$ | $\dot y=z-2y$ |
| Swapped | $\dot z=u-2z$ | $\dot y=z-y$ |
| Copy | $\dot z=u-z,\ \dot c=u-c$ | $\dot y=c-2y$ |

Measuring $z$ distinguishes the swapped stage. It cannot distinguish the driver from the passive copy. With equal priors the driver's posterior is at most 1/2 however many passive data are collected. A selective unit change of $z$ produces a change of 0.25 in $y$ after $\log 2$ time units for the two drivers, and zero for the copy.

With known calibration, Gaussian SD 0.25 per reading, independent observations and equal priors, one passive pair measures $z$ at $\log 2$ and $\log 4$ after a unit step. One intervention pair measures $y$ under the selective change and an independent control. The binary comparisons take 11 passive pairs and 33 intervention pairs separately. Together those only yield 81.56% probability of reaching 95% posterior in favor of the true driver among **all three**. The least total cost to reach 90% is **54 pairs**. The best split at that cost is 17 and 37 (90.4355%). The best 53-pair split reaches 89.9001%. Orion independently reproduced the calculation. An unintended shift of 0.05 toward one another under both driver and copy raises the binary intervention requirement from 33 to 91 pairs. At 0.125 the predictions may coincide.

That 108-reading total concerns relative preference among three fixed mechanisms under ideal selectivity. Its equality to the primary F6P count is coincidental. None of the nine benchmark cases was assigned a causal verdict by this experiment.

## Reproduce or apply to another problem

Activate the project environment and use `PYTHONPATH=src:.`. The [standalone example](../scripts/physical_evidence/example.py) writes a synthetic question and measurement without any saved benchmark files. The placeholder forecast digest in the example stands for a fixed fictitious model.

```bash
export PYTHONPATH=src:.
dest=output/physical-example
python -m scripts.physical_evidence.example --dest "$dest"
python -m scripts.physical_evidence.example --dest "$dest" --verify
python -m scripts.physical_evidence.predictive --question "$dest/question.json" --dest "$dest/predictive"
```

For a real question use the exact fields of [Question and Observation](../scripts/physical_evidence/protocol.py). Supply a frozen forecast digest, a physical link, distinct pilot and assessment IDs, proposed and rival feature matrices at those positions, noise model, physical tolerance, decision thresholds and a fixed repeat count. An external caller is responsible for authenticating that forecast and the physical link. The study adapter verifies those identities from sealed records. The numerical interface does not infer physical names.

```bash
python -m scripts.physical_evidence plan --question question.json --dest decision
# Preserve the printed plan hash separately. New readings must identify that plan.
python -m scripts.physical_evidence assess --question question.json --dest decision \
  --measurement measurement.json --pin "$PLAN_HASH"
```

A measurement file has one row per replicate, one column per position in the committed order. The mean is computed once at the chosen budget. The assessment records a digest of the measurement array and the decision. Keep the readings with the plan. A changed plan, sensor identifier, participant trace or location order cannot be silently substituted. The procedure withholds on missing links, saturation or unsupported calibration. Its runtime uses numerical tolerances and checks for ill-conditioning. The proofs are in real arithmetic.

For a series of increasingly demanding claims, use the [ordered interface](../scripts/physical_evidence/sequence.py) with a fresh destination. The same question now starts with a constant rival, followed by `rivals`. Optionally add `additional_groups`, an ordered list of nonempty lists. Each new alternative has a unique `label` and a `positions` matrix with one row per registered measurement location. For example, a group can contain one joint matrix of products and a separate matrix of lagged values. These matrices define comparisons only. They never supply additional observations or change the working prior. A constant is already included. Supply every group before the assessment. The plan commits to their contents and order.

```bash
python -m scripts.physical_evidence.sequence plan --question series.json --dest series
# Use this plan's independently saved digest in the measurement and the command.
python -m scripts.physical_evidence.sequence assess --question series.json --dest series \
  --measurement readings.json --pin "$SERIES_HASH"
```

In `plan.json`, each reached level gives `integer_bracket` and the proposed budgets at the pilot prediction. A nonpositive margin means the specified alternatives cannot be distinguished at that mean. An absent sufficient count can also mean the search cap or a loose bound. Only matching finite lower and upper counts prove a minimum. A bracket that straddles the selected count gives no assurance of meeting the power goal. Recording a plan fixes a budget and grants no endorsement. The final decision uses the actual readings and the same priors at every level. In `assessment.json`, `open_tests` reports which clauses missed the error cutoff. A separate `posterior_passed` flag gives the other gate. The first unresolved or blocked claim stops the assessment. Add `--verify` to either command to check exact replay. A single-question digest is invalid for an ordered assessment.

The same sequence is also available through the [Python interface](../scripts/physical_evidence/nested.py). Call `claims = nested.tracking(coordinate, additions)` followed by `claims.assess(prior, mean_reading, sd, policy)`. The numerical interface expects one proposed calibration space, an ordered tuple of nonempty rival groups and the known standard deviation **of each coordinate of the average**. The caller must have checked the link, identities and observation design. Keep the prior, positions, noise law, cutoff and budget common to all levels.

For the historical run, use the [pinned development archive](PHASE_C_VERIFICATION_REVISION_FREEZE.md) on the same numerical stack. The release includes source and digests, with large inputs and results kept outside Git. The entry point below consumes the existing training and extra-sensor records. It does not execute the prior study's forecast evaluation.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 BLIS_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
base=output/mechanism-reproduction-20261228
out=output/physical-evidence-20261228
python -m scripts.physical_evidence.reproduce --source "$base" --dest "$out"
python -m scripts.physical_evidence.reproduce --source "$base" --dest "$out" --verify
python -m scripts.physical_evidence.review --source "$base" --root "$out"
python -m scripts.physical_evidence.review --source "$base" --root "$out" --verify
python -m scripts.physical_evidence.support --source "$base" --root "$out"
python -m scripts.physical_evidence.support --source "$base" --root "$out" --verify
```

**General use.** The numerical decision takes traces and an observation contract. It uses no benchmark identifier, formula name or biological dictionary. For example, labelling a state “phase” does not tell the solver how to compare angles modulo a period. An angle sensor would need a justified unwrapping convention or a different observation model. The study adapter, report labels and numerical fingerprints identify this particular experiment. The adapter is separate from the decision.

**Cost.** For $n$ positions and a prespecified list of low-dimensional linear calibration spaces of ranks $d_j$, projecting one new measurement vector costs $O(n\sum_j d_j)$ arithmetic operations after the bases are built. The posterior additionally projects a mean for each of $K$ mixture components. A direct implementation therefore costs $O((1+K)n\sum_j d_j)$ for projections plus $O(KJ)$ scalar tail evaluations for $J$ spaces and the mixture weight calculations. A batch of independent simulations repeats this work, with checkpoints by study and budget. Searching over $m$ possible shared time fractions with $k$ retained requires $\binom m k$ choices under the exact timing rule. This cost can dominate when many positions are candidates. These counts exclude the original ODE fit and the initial rank and conditioning checks. Section 6 of the theory gives a separate complexity bound for the causal comparison.

Start with `ASSESSMENT.html`, `SUPPORT.png` and `SUPPORT.csv` for the integrated result. `RECONSTRUCTION.csv` gives per-signal checks. `REPORT.html` contains the original comparison and `FULL_REPORT.html` adds the first sensitivity analysis only. Both are retained in the integrated report with their original scope. A rerun reuses compatible checkpoints. Verification recomputes the results and checks them against immutable records. If numerical dependencies differ, exact reproduction may require the original environment.
