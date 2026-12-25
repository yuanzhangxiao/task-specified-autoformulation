# Milestone A · When does an LLM improve the search for hidden dynamics?

**Keep the integrated design. Protect a strong numerical candidate while
the LLM proposes alternatives.** Across 48 simulated systems the full
hybrid reduced mean forecast NMSE by 11.3%. Most systems tied, the
median rose slightly, and the uncertainty interval included zero.
On six measured devices the full hybrid tied on four and lost on two.
One poor choice on the tanks accounted for almost the entire increase
in mean error there. The current allocation of fits does not justify
making this version the default.

The algorithm and Qwen perform different scientific tasks. Qwen suggests
what might carry a memory, what an intervention should reveal, and
optionally how to represent the effect mathematically. The algorithm
chooses the equations, estimates the coefficients, tests the predictions
and records disagreements. A good trajectory can support using a model
while leaving its interpretation unresolved.

[Registration](PHASE_C_TRANSFER_HYBRID_PLAN.md) ·
[Mathematical method](PHASE_C_TRANSFER_HYBRID_METHOD.md) ·
[Pre-score commitments](PHASE_C_TRANSFER_HYBRID_LOCK.md) ·
[Data sources and replay](PHASE_C_TRANSFER_HYBRID_REPLAY.md)

The local interactive report is `output/transfer-hybrid-20261224/report/REPORT.html`.
It includes the selected ODEs, Qwen's hypotheses, reserved trajectories,
alternative graphs, and both fitting budgets. The local figure
`output/transfer-hybrid-20261224/examples.png` compares three examples.
The numerical exports include `systems.csv`, `paired.csv`, `records.csv`
and `models.json` in the report directory.

## Which part did Qwen supply?

| Search | Source of hidden pathways | Choice of functions |
|---|---|---|
| **D** | Numerical ranking of supplied input combinations and response types | Algorithm searches the common menu |
| **L** | Same ranking, with up to two invitations per round for Qwen hypotheses | Algorithm searches the same menu |
| **LF** | Exactly the same Qwen hypotheses as L | Algorithm also tries Qwen's proposed functions on the nominated paths |

A hypothesis identifies a driver and one of six kinds of memory. Qwen
can predict the sign and how much the peak changes when a step doubles.
It also writes a possible interpretation. Only explicit fields enter
the numerical search. The second call can supply two scalar functions
per path. The algorithm decides whether a function acts before or
after the memory, estimates rates, gains and any declared inner scale,
and decides which terms to retain. It checks the sign and step ratio
both before and after fitting. A disagreement after fitting stays visible.
The framework cannot infer the truth of a free-text explanation from
these two checks.

These are new searches from scratch with a common continuous-time,
single-output constructor and the project's graph interface. All methods
use the same finite set of drivers and dynamical building blocks. LF
can extend the scalar functions within a restricted expression grammar.
The specialized solvers of the 28-task evaluation were outside this
comparison. The official scores for those tasks still describe the
version that produced them.

## What was held out?

- **32 controlled systems.** Fresh numerical parameters, commands, noise
  and roles. A principal response and a second nuisance response jointly
  drive the observation. Half the systems have a main function in the
  numerical menu. For half, the true single function is absent. Sums
  of available terms can still approximate it.
- **16 additional simulations.** New commands and parameters in four
  nonlinear families previously studied with Orion. These check transfer
  to new draws within familiar families.
- **Six measured devices.** New to the project, drawn from
  [Nonlinear Benchmarks](https://www.nonlinearbenchmark.org/benchmarks).
  We reserved parts of their public estimation data, including two
  continuous-record forecasts. No competition test score is claimed.
  Prior exposure of Qwen to public data is unknown. The three mirror
  outputs are modeled separately and contribute one device average.

All simulated systems receive the same anonymous task description.
Only the measurement adapters supply device descriptions, file layouts
and observation splits. Search has no switch on system, domain, label or
true equation. The generator and scoring key stay separate. A control
search reversing the order, removing descriptions and setting the external
sample interval to one reproduced all 56 numerical searches exactly. Rates
are fitted in sample units. This checks invariance of the numerical path
to those metadata. The hybrids deliberately use the supplied description.

Every method used the same internal estimation and selection partitions,
then refitted its output gains on all available training observations.
We locked every selection and issued predictions from the inputs before
scoring any reserved outcomes. All **688 records and 86,355 output
measurements** were scored. There were no refit or forecast fallbacks.

## Results

Each number below is a mean NMSE. For each output the denominator is
the variance of its training observations. We averaged equally over
records, then seeds, outputs and systems. The final column compares LF
with D as **lower / tied / higher** error. A tie requires the difference
to be at most the larger of 0.0001 and 5% of the smaller error.

| Systems | Count | D | L | LF | LF vs D |
|---|---:|---:|---:|---:|---:|
| Function in the menu | 16 | 0.002099 | 0.002154 | 0.002154 | 0 / 14 / 2 |
| Function outside the menu | 16 | 0.106826 | 0.100218 | 0.090708 | 4 / 9 / 3 |
| New draws in earlier simulator families | 16 | 0.107206 | 0.098860 | 0.098860 | 5 / 8 / 3 |
| **All simulations** | **48** | **0.072043** | **0.067077** | **0.063907** | **9 / 31 / 8** |
| **Measured devices** | **6** | **0.238892** | **0.468778** | **0.469131** | **0 / 4 / 2** |

| Comparison | Simulations, lower / tied / higher | Difference in means | 95% paired interval | Devices, lower / tied / higher |
|---|---:|---:|---:|---:|
| L minus D | 8 / 31 / 9 | −0.00497 | [−0.01406, +0.00254] | 1 / 3 / 2 |
| LF minus L | 1 / 46 / 1 | −0.00317 | [−0.00965, +0.00014] | 0 / 5 / 1 |
| LF minus D | 9 / 31 / 8 | −0.00814 | [−0.01862, +0.00067] | 0 / 4 / 2 |

The intervals are descriptive percentiles from 10,000 paired resamples of
whole systems within each simulated group. The simulation medians were
0.01581, 0.01696 and 0.01696 for D, L and LF. The device medians were
0.15174, 0.15276 and 0.15276. Neither superiority nor equivalence is
established. The two seeds and multiple records do not increase the
number of independent systems.

| Measured device | D | L | LF |
|---|---:|---:|---:|
| Cascaded tanks | 0.688819 | 2.071091 | 2.071091 |
| Coupled drives | 0.258283 | 0.258283 | 0.258283 |
| Parallel Wiener–Hammerstein circuit | 0.033427 | 0.030302 | 0.032420 |
| Positioner | 0.002604 | 0.003203 | 0.003203 |
| Silverbox | 0.045188 | 0.047246 | 0.047246 |
| Steering mirror | 0.405028 | 0.402545 | 0.402545 |

**Sensitivity to individual cases.** As a descriptive check after scoring,
removing the tanks gives means of 0.14891, 0.14832 and 0.14874 on the
other five devices. In the outside-menu group the two largest LF gains
were Draws 31 and 28. Removing both gives 0.04930, 0.05100 and 0.05116
on the other 14. We retain every case in the main comparisons.

## What the additional computation bought

The budget was four rounds of six fits, each capped at 24 parameter
trials. The numerical search supplies the first four choices at each
round. The hybrids may spend the remaining two on nominated paths.
Unused places revert to numerical rank. Cached work is charged wherever
used. D was calculated once and charged against each of the two seeds.

| Across 56 outputs and both seeds | D | L | LF |
|---|---:|---:|---:|
| Candidate fits charged | 2,688 | 2,688 | 2,688 |
| Actual parameter trials charged | 62,396 | 62,557 | 62,373 |
| Extra columns screened per round beyond 916,862 ordinary columns | 0 | 0 | 5,920 |
| Average terms per selected model | 3.27 | 3.40 | 3.40 |
| Average hidden coordinates per model | 4.48 | 4.72 | 4.71 |

We also replayed each output at the smallest realized number of parameter
trials across all methods and both seeds. Each method then spent **61,476**
trials. The simulation means were 0.07202, 0.06737 and 0.06417.
The device means were 0.23886, 0.46877 and 0.46913. This addresses a
difference in fitting work. The LLM and extra screening still cost more.

Qwen3.8-27B on ACES used 112 state requests and 108 function requests,
469,118 tokens and 1,562 cumulative provider seconds. L and LF share the
state requests. Four state requests left no usable route. Both hybrids
reverted to ordinary ranking in those cases.

- **Latent states.** The parser retained 294 nominations. In LF, at least
  one term fitted through a Qwen invitation survived in 22 of 112
  output–seed pairs. Of 23 such terms, 18 matched all their formal
  predictions after fitting. Fourteen specified only the sign, with
  13 agreements. Of the nine that specified both predictions, five agreed.
- **Functions.** Of 580 suggestions, 320 were numerically redundant
  by the bounded check, two failed and 258 were usable. These represented
  42 empirical classes. Extra functions received 89 candidate fits.
  Compared with L, LF changed four final equations. Only **two** of the
  112 selected LF models retained a distinct proposed function.
- **Known mechanisms.** On the 32 controlled systems, two seeds gave 64
  opportunities. At least one Qwen nomination included the true principal
  driver in 50, and the correct driver and memory in 19. Both step facts
  were specified on that path in 10 and both were correct in three.
  The 19 matches covered 15 systems. The three correct pairs covered two
  systems. The final model contained the true driver and memory in 56/64
  for D and 55/64 for each hybrid. These counts allow spurious extra terms.
  They offer no evidence of improved mechanism recovery on this panel.

## Three cases to inspect

These illustrations were chosen after scoring. In each one the figure
uses seed 617 and the record containing the largest absolute difference
between the issued LF and D forecasts. The choice of that record uses
the forecasts alone. All quoted NMSEs use every held-out record for the
system. Time below counts sample intervals. Inputs $x_i$ are divided by
their estimation RMS and the hidden coordinates start at zero.

### Draw 28 · Qwen suggested a function the algorithm could use

The main simulated contribution was proportional to the absolute value
of a filtered input. Qwen proposed a lag driven by $x_2$ and the function
$f(X)=X^2\exp(-|X|)$. The search could apply it to the input or to the
state. It chose the latter. The fitted equations below use rounded coefficients.

\[
\begin{aligned}
 z_1' &= 0.353568(x_2-z_1), &
 z_2' &= 0.278973(x_1-z_2), &
 z_3' &= 0.447647(x_2-z_3),\\
 \hat y &= 0.0459263 + 2.49734\,z_1^2 e^{-|z_1|}
          +0.226036\,z_2+0.137776\,z_3^2 .
\end{aligned}
\]

The main lag rate was close to the generating rate 0.36908. D used
a square of the filtered input. At record 10, sample 19, D predicted
4.86 and LF predicted 2.17 against 2.82 observed. For this seed,
D, L and LF scored **0.32472, 0.34327 and 0.03438**.
Seed 829 gave LF 0.34327. The LF mean was 0.18883.

This is an improved approximation. The proposed map eventually decreases
to zero as the magnitude grows, unlike absolute value. Other fitted terms
also changed. We cannot infer recovery of the true law from this example.

### Draw 43 · A useful pathway with a failed prediction

Both Qwen draws nominated a two-stage response driven by
$u=(x_2+x_3)/\sqrt{2}$. D never fitted this combination. The algorithm
chose an ordinary sine after that response. Its contribution was

\[
 z'=0.305641(u-z),\qquad w'=0.305641(z-w),\qquad
 \Delta\hat y=2.86237\sin(0.125w).
\]

The NMSE fell from **0.13785 to 0.05188** in both hybrids for both seeds.
The second call supplied no necessary new mathematics. Qwen predicted
less than doubling for a doubled step. The fitted term gave a peak ratio
of 1.984, inside the predeclared doubling interval [1.8, 2.2].
The model can be useful for prediction even though this specific
interpretation failed its check. At the point of largest forecast
disagreement the simpler model was closer. A single time point cannot
replace the whole-record comparison.

### Cascaded tanks · What the formal check missed

Qwen described a temporary linear rise and nominated accumulation with
positive sign. It left the doubling field open. The algorithm put a
cubic after the integrator. This ordinary function was permitted in L as
well as LF. The contribution was

\[
 z'=x_1,\qquad \Delta\hat y=8.58288\times10^{-9}z^3 .
\]

For a positive constant command this term grows as the cube of time.
The sign checks out but the math does not encode a temporary linear rise.
At the end of the record the accumulated normalized input was 950.60,
making the contribution 7.37. The hybrid predicted **10.88** against
**3.68** observed. D predicted **5.30**.

The first round gives an explanation that was available in training.
D's fifth candidate used $z'=0.01587(x_1^3-z)$ and a linear observation
of $z$. Its internal selection NMSE was 0.13148 against 0.18201 for
the chosen hybrid. The hybrid spent both unprotected fits on nominations
and never fitted this candidate. On all training rows after refitting,
the hybrid looked better, 0.10723 against 0.28710. On the continuation
it scored 3.45336 against 0.68882. Seed 829 retained the numerical
solution. The gap here concerns allocation and the meaning of a state.
It occurred even in the arm with no extra mathematical functions.

## A measured example where the algorithm chose the function

The parallel circuit was the one device on which **L** improved on D
by more than the tie tolerance. At seed 829, Qwen proposed a damped
oscillatory response with a positive peak and less than doubling in
magnitude. The algorithm fitted an ordinary saturation **before** that
response. For a normalized voltage $x$, the contribution was

\[
 u=\frac{x}{1+0.12912|x|},\qquad
 z'=0.08590w,\qquad
 w'=0.08590(u-z-0.94338w),\qquad
 \Delta\hat y=0.23753z .
\]

The simulated peak rose from 0.24952 to 0.44783 under doubling, a ratio
of 1.795. This only narrowly met the cutoff of 1.8. The same structure
had also received a fit at an earlier stage in D. Qwen gave it priority
as a fourth term in a different model. NMSE on the 25 reserved records
was 0.03343 for D and 0.02798 for L at this seed. LF retained the other
distinct proposed function in the study, $\tanh^2(X)$ before a different
oscillatory response, and scored 0.03222. These observations support
testing the proposed dynamics. They cannot identify a specific electrical
component inside the device.

## What can the measurements distinguish?

Among LF's 112 output–seed pairs, 67 had another graph in the selection
band. Eighteen had an alternative that differed by more than 0.05 training
standard deviations RMS on the reserved commands. At their estimation
gains, the preferred model scored better in three, tied in 11 and scored
worse in four. These are comparisons **before** the all-training refit.

On coupled drives with seed 617, one model used two parallel two-stage
lags. It squared the input to one and the output of the other. A competing
graph used one two-stage lag and two oscillatory velocity responses.
Their internal scores were 0.30869 and 0.32373.
The simpler graph won on the prescribed rule. At the point of largest
separation it was slightly closer to the measurement. Over the full
reserved command the alternative did better, 0.16564 against 0.25110.
This is a reason to report a distinguishable rival with its proposed
test and uncertainty.

## Additional diagnostics after scoring

**Does the hybrid numerical search depend on the task name?** We
held the validated Qwen proposals fixed and repeated all searches in
reverse order, replacing every description by the same placeholder
and every external sampling interval by one. For all 56 outputs the
candidate traces, selected coefficients and equal-trial replay matched
exactly across D, L and LF. This is a check on what the algorithm uses
after nomination. Changing Qwen's own prompt could change its proposals.

The [trace audit](../scripts/transfer_hybrid/attribution.py) reads sealed
candidate logs and never refits a model. It compares equation structures
as unordered collections of driver, memory type, expression and placement,
preserving repetitions and ignoring fitted parameters. A shared structure
does not imply identical fitted dynamics. The unit here is an output and
a seed, so repeated observations on the same system are correlated.

| Was the structure selected by D present among LF's fitted candidates? | Pairs | LF lower | Tied | LF higher |
|---|---:|---:|---:|---:|
| Yes | 62 | 9 | 53 | 0 |
| No | 50 | 6 | 20 | 24 |

In 23 of the 24 losses we traced the first missing edit to a round that
started from the same fitted terms. The protected choices agreed, and a
Qwen invitation displaced D's fifth choice 13 times and its sixth choice
10 times. Once, the two methods had already continued from different
parents. **In 21 of these 24 losses no invited term survived in LF.**
A nomination can change the outcome by diverting a fit even when its
own term eventually drops out. In 13 losses D's original winner was at
least as good on internal error and complexity and strictly better on one.

Conversely, in 11 pairs LF retained a nominated driver and memory type
absent from all 24 D fits. Six improved, three tied and two worsened.
These paths were already expressible in the common graph language.
Qwen changed which ones received a fit. This comparison is conditional
on retention and cannot estimate the effect of changing the allocation
policy on a fresh system.

**A unit convention matters.** For the outside-menu group, zero of
32 LF draws supplied the exact missing map on the right path in the
coordinates used by the constructor, under the bounded numerical check.
Draw 32, seed 829, came close in a specific way. Qwen supplied
$X/(1+X^2)$ on the right lag. This is the generating law in raw units.
Here the input RMS was 0.77666. Linearity of the lag means that, up to
an outer gain, the law in normalized units was $X/(1+0.60320X^2)$.
The proposed expression had no free inner scale. It was fitted in
slot five and dropped. A future search should distinguish a missing
functional family from a missing scale parameter.

## Decision for the next comparison

I would keep Qwen in the framework, give the numerical constructor
responsibility for the realized equation, and treat a verbal hypothesis
as a claim with a separate status. Two safeguards merit a fresh comparison.

1. **Protect a common numerical model.** For example, let all three arms
   spend 18 of 24 fits on an identical three-round search. Keep its
   winner eligible. Spend the final six on numerical alternatives,
   Qwen pathways or Qwen pathways with extra functions respectively.
   Compare the new candidates against that winner on the same internal
   reserve. This protects access to the 18-fit model. It cannot guarantee
   the result of the full 24-fit search or performance on unseen records.
2. **Check the consequence of the realized equation.** Make statements
   such as boundedness under a sustained input or a temporary rise
   explicit and optional alongside sign and scaling. If a fitted law
   contradicts a claimed consequence, flag the hypothesis separately
   from retaining a useful predictor. Unsupported claims stay unresolved.

These are proposed future changes. The results above all use the
originally registered policy. None of the held-out measurements were
used to choose the models.

## Reproduce the analysis

Use the [replay instructions](PHASE_C_TRANSFER_HYBRID_REPLAY.md) and
the original saved journals. For the completed run, the following
commands verify the linked artifacts and reproduce the offline exports.
The trace audit is separate and subsequent to the main comparison.

```bash
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 MKL_DYNAMIC=FALSE
R=output/transfer-hybrid-20261224
M=scripts.transfer_hybrid
S=70eb465140e98f74939a9185682c8351f3d07355994d2e48330dd54e2a86f958
SUMMARY=$(python -m "$M.compare" "$R" "$S")
python -m "$M.report" "$R" "$SUMMARY" "$R/report"
python -m "$M.attribution" "$R" "$SUMMARY"
```

| Artifact | SHA-256 |
|---|---|
| Summary | `ae0308cddb7ad708105062bfd4b7bcc1818ab905bd12f655b8a2b1c56a295910` |
| Offline report manifest | `b754781e33988b6f044da78cd5695f47e6073450ceb3c9588d96ad9dac157a60` |
| Secondary trace audit | `213f23ad5dd56b04ee06168983d85b7ef0781f0b0e777bb0f1e2cf5db3c565bb` |
| Hybrid metadata replay | `1cebca2f4967d401206a80ffaa922a08f5e6627eaeba5720053ab0897328a5b1` |

<details>
<summary>Recheck the hybrid with task metadata removed after nomination</summary>

The following optional check verifies the same training traces without a
new language model call. It requires the study environment and journals
from the replay instructions. It uses neither the scoring key nor any
held-out measurement.

```bash
DESIGN=5da0833e2b236e144d4b7eb425ad89a914e1cfad4f53d08ca3f50ff05cb89b0c
DECISIONS=71ffbb57e639cb7f32aaea0b7ff099d0d462589da40973af416c0f0a656ca3fe
python - "$R" "$DESIGN" "$DECISIONS" <<'PY'
import sys
from dataclasses import replace
from pathlib import Path

from scripts.formal_evaluation import identity as ids
from scripts.transfer_hybrid import records, train

root, design, decisions = sys.argv[1:]
root = Path(root)
data, history = train.open_run(root, design, decisions)
states, forms = train.verified_proposals(root, design, history["states"], history["forms"])
new = root / "metadata-check"
new.mkdir(exist_ok=True)
proofs = {}
for key, spec in sorted(data["cases"].items(), reverse=True):
    ref = ids.read(root / "decisions" / (key + ".json"), history["results"][key])
    context = ref.pop("context")
    ref.pop(ids.DIGEST)
    sample = replace(records.training(root, key, spec), description="Single sensor", dt=1.0)
    policy = train.policies(key, states, forms)
    want = ids.content_hash(ref)
    receipt = {"training":context, "metadata":[sample.description, sample.dt], "expected":want, "achieved":want}
    path = new / (key + ".json")
    if path.exists():
        proofs[key] = ids.read(path, ids.content_hash(receipt))[ids.DIGEST]
    else:
        stripped = train.paired(sample, policy)
        if ids.content_hash(stripped) != want:
            raise ValueError("Mismatch for " + key)
        proofs[key] = ids.write(path, receipt)[ids.DIGEST]
    print(len(proofs), key, "identical",flush=True)
print(ids.write(root / "metadata-check.json", {"decisions":decisions,"proofs":proofs})[ids.DIGEST])
PY
```

</details>

The [forecast commitments](PHASE_C_TRANSFER_HYBRID_LOCK.md) cover the
independent numerical replay and the development boundary. Raw recordings,
model replies, fitted arrays and generated exports stay outside Git.
