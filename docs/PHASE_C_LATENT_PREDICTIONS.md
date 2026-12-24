# Can an LLM make a latent-state hypothesis testable?

T2 development study, 24 December 2026. Companion to the
[latent-state graph experiment](PHASE_C_LATENT_HYBRID.md).

**Use Qwen to suggest competing explanations and what should differ.
Have the algorithm compute whether anything observable actually differs.**
This extends two responsibilities of the proposer, defining the latent
state and predicting the direction of its effects. Evaluation and selection
remain with the runtime. This study adds a diagnostic to existing graphs.
The official frozen method and its recommendations are unchanged.

Of 28 requests without equations, Qwen3.8-27B completed 25. Two described
pairs of explanations consistent with **disjoint sets of the four supplied
equations**. One clarification with feedback raised that count to four.
The two added pairs both involved withdrawing a claim. Separately, given
equations, Qwen struggled to choose a measurement and predict its direction.
Across the eight frozen graphs, the original one-stage response remained
competitive in every full-trajectory comparison.

### Worked example with an observable difference

For a negative pathway from `v02` to the rate of change of `v01` in
an anonymous T2-hard task, Qwen suggested proportional removal capacity
and a finite pool of removal agents. It predicted a twofold increase
under a doubled stimulus in the first case and a smaller increase in
the second. It predicted a nonzero initial slope and immediate decline
after a pulse for both. Qwen had no candidate equations or trajectories.
These claims selected a one-stage proportional equation and a one-stage
saturating equation from the available families.

In the perturbed panel the algorithm chose the minimum of `v01` four
to eight original time constants after the largest departure of `u01`
from its initial value. It chose the rule using fitted training forecasts,
before comparing the selected feature with its observation.

| Event | Measurement window | Observed | Proportional | Saturating |
|---|---:|---:|---:|---:|
| `train_005` | 61.92–118.84 | 280.874 | 279.140 | 300.967 |
| `val_001` | 151.92–208.84 | 263.115 | 261.629 | 259.842 |

The proportional response was closer on both events. Its validation NMSE
across all outputs and four validation events was 0.002984 versus 0.018639.
The forecast order **reversed** between events. This illustrates why an
isolated prediction about doubling cannot be read as an ordering of the
actual measured levels. The local verdict also depends on tolerance. At
0.05 training SD (±1.752) only the proportional prediction matched both
times. At 0.01 SD neither did. At 0.10 SD both matched the validation
measurement. This example was selected for illustration after scoring.

### Worked example with unresolved physical meaning

For the named T2-easy pathway $I\to z\to U$, Qwen proposed
**effect-site insulin concentration** and **the fraction of activated GLUT4
transporters**. The first hypothesis used first-order distribution and
proportional action. The second invoked a threshold for activation and
saturation. The first answer also predicted more than doubling for the
linear mechanism. For the other mechanism it paired a flat initial tangent
with immediate decline after a pulse. The runtime reported that the
first doubling claim, and the second combination of onset and shutoff
claims, were unsupported by the four equations.

Qwen withdrew both the doubling claim for the first mechanism and the
shutoff claim for the second. Its prose said “exactly twice” for the
first but its structured field said “unknown”. Only the structured field
counted. That left either one-stage equation for the first explanation and
a two-stage saturating equation for the second. These are approximations to
the stated behaviors. None explicitly models a transporter or a hard threshold.

On the canonical panel, the measurement was the maximum of $U$ from
27.04 to 49.08 in `train_009`. The observed value was 3.011, the
one-stage estimates were 3.306 and 3.922, and the two-stage estimate was
3.965. **All missed** the ±0.097 tolerance. The same rule on `val_002`
gave 6.407 observed versus 6.199, 6.093 and 6.107. Again, none matched.
The one-stage proportional response had lower validation NMSE overall
(0.009352 versus 0.022649 for two stages with saturation). Its better
forecast leaves the physical interpretation unconfirmed.

## The scientific question and the division of work

A name like “remote action” leaves many equations possible. Two useful
follow-ups are “would the effect continue to build just after the stimulus
ends?” and “would doubling the stimulus double the eventual effect?” The
answers constrain the number of delay stages and the shape of the response
separately. The second question needs more than one
stimulus size if the gain is unknown.

| Responsibility | Qwen | Deterministic runtime |
|---|---|---|
| Propose a meaningful hidden state | Offer two possible explanations of a given pathway and the assumptions behind them | Supply the signed role from the fitted graph and keep the assumptions attached to their source |
| Specify dependencies and expected directions | Predict onset, response to doubling and behavior immediately after a pulse | Find **every** available equation compatible with the stated predictions, including partial answers |
| Choose an observation | In a separate comparison, suggest which input schedule, time window and statistic would show a difference | Compute predicted differences in the coupled model and choose a supported measurement before checking outcomes |
| Evaluate and select | No access to fits, outcomes or rankings | Compare against the data, keep ties, flag double misses, and record which predictions were never testable |

The first two rows are linked. A mechanistic name alone receives no credit.
The third row tests an independent possible contribution from an LLM.
Neither use of Qwen delegates model selection to it. The experiment starts
from existing graphs. It does not claim to discover these pathways anew.

## How a prediction becomes an equation

Write $x$ for the centered, scaled driver and $h$ for the response in the
same coordinates. The constructor supplies two operations. It can pass the
signal through one or two stages, and the input map $\phi$ can be linear
($x$) or saturating ($x/(1+|x|)$). Both use positive gain $g$ and mean
response time $\tau$. The center is the median initial memory over training
events. The scale is the 95th percentile of absolute driver departures
from that center, with a maximum fallback on sparse signals. Each graph
retains its original initial response. A second stage starts at the same
value as the first.

$$
\tau\dot h=g\phi(x)-h
\quad\text{or}\quad
\tau\dot w=2(g\phi(x)-w),\qquad \tau\dot h=2(w-h).
$$

For an isolated positive step of size $A$ starting at the reference
equilibrium, set $u=t/\tau$ and $b=g\phi(A)$. The responses are

$$
h_1=b(1-e^{-u}),\qquad h_2=b\big[1-(1+2u)e^{-2u}\big].
$$

The initial slopes are $b/\tau$ and zero. When the input switches off
at any finite $T>0$, the first slope becomes $-h_1(T)/\tau<0$. The second
is $2(w(T)-h_2(T))/\tau=4b(T/\tau)e^{-2T/\tau}/\tau>0$. This gives a
parameter-independent way to tell the two hypotheses apart **if the
isolated effect is observable**. A saturating response grows by a factor
$2(1+A)/(1+2A)<2$ under doubling. With one amplitude alone a free gain
can absorb the factor $1/(1+A)$. The check concerns changes from the
specified reference, and the sign of the receiving coefficient must be
applied to any signed comparison.

These calculations describe a controlled mathematical input. In T2,
plasma insulin is a simulated state. An infusion schedule does not set
its value. When the hidden process acts on a rate, the observed level
also integrates other contributions. The runtime therefore simulates all
feedback paths and checks a prediction of a **measured level** separately.
It never uses a measured future value as a driver.

For two disjoint sets of compatible equations $A,B$ and a scalar
measurement rule $m$, let $p_i(m)$ be its forecast under member $i$.
Compute

$$
d(m)=\frac{\max\big\{0,\min_A p-\max_B p,\min_B p-\max_A p\big\}}{s_y},
$$

where $s_y$ is the training standard deviation of the recipient. This
is the largest common signed margin for the finite sets of fitted models.
The search maximizes it over available rules whose separation exceeds a
numerical guard, abstaining if there are none. If $d(m)>2\epsilon$, the triangle inequality prevents
an observation from being within $\epsilon s_y$ of a member on both sides.
It can still miss both. A separate analysis takes ranges over nearby
parameter choices. These finite calculations give no confidence level
for a biological hypothesis.

The primary descriptive tolerance is $\epsilon=0.05$, with sensitivity
at 0.01 and 0.10. A local preference means **one side alone** has a match
at that tolerance. The full-trajectory ranking uses a separate NMSE band of
$\max(10^{-4},0.05\min(L_A,L_B))$. Only training outcomes enter fitting.
The rule for choosing the event and statistic uses the public schedules
and predicted curves. Because the fits already used the training data,
a local training match is an in-sample diagnostic. The same rule is applied
unchanged to the validation schedules when available.

## What the run showed

There were eight frozen graph presentations and five additional routes from
the earlier Qwen nominations. All eight presentations share just four
numerical panels across named and anonymous tasks. Each presentation has
16 training and four validation events. Four frozen graphs have a positive
hidden effect on the level of disposal, four a negative effect on the
glucose rate. The five earlier additions cover four positive paths to
disposal and one negative feedback on a rate. These are descriptions of
what was found. The code does not supply those roles by name.

The graphs supplied seven distinct combinations of public text and role.
We reused identical requests across graphs and kept the two graph sources
separate. Counts of proposals, graphs and comparisons answer different
questions. Repeated prompts, seeds, presentations and measurements sharing
data are dependent. No percentage below is an estimate of population power.

### 1. Can Qwen supply a pair of testable explanations?

For each role we asked for two names, short assumptions and predictions,
at seeds 100 and 101 and in two decoding conditions. Qwen had neither the
response equations nor trajectories. It completed 11 of the 14 original
requests and all 14 with thinking disabled. Both initially distinct pairs
came from original requests on anonymous tasks. Both distinguished
proportional from saturating reception in a single stage.

| Condition | Pairs | Disjoint | Overlap | Outside family | No answer | Graph comparisons | Only one matches training | Only one matches validation |
|---|---:|---:|---:|---:|---:|---:|---:|---:|
| First requests, both decoders | 28 | 2 | 0 | 23 | 3 | 4 | 1 | 2 |
| Complete first requests | 25 | 2 | 0 | 23 | 0 | 4 | 1 | 2 |
| One review alone | 25 | 2 | 3 | 20 | 0 | 4 | 1 | 2 |
| One review with feedback | 25 | 4 | 5 | 16 | 0 | 7 | 1 | 3 |
| Weaken claims algorithmically, diagnostic only | 25 | 9 | 16 | 0 | 0 | 15 | 5 | 8 |

The feedback listed only minimal groups of properties our available
equations could not satisfy together. It never suggested a preferred
answer. In 21 matched requests neither review produced distinct predictions,
in two both did, in two feedback alone did. No request succeeded only
without feedback. Qwen withdrew 43 claims across 15 pairs with feedback and
changed four values across three pairs. A more permissive match can come
from *less* information. The final row keeps all equations tied for the
fewest disagreements, even when they violate explicit claims. It measures
the effect of weakening assumptions, outside our proposed acceptance rule.

On the frozen graphs alone feedback went from one to two implementable
pairs of 16 complete requests. The latter mapped to four comparisons.
One matched only one side on training. On validation, two matched one side,
one matched both, and one matched neither. Among the other three graph
comparisons after feedback, one validation schedule lacked the required
input change. The runtime did not substitute a different event.

**An empty set can expose a limitation of the library.** Among 50 individual
explanations from complete first requests, 38 included an unsupported
combination. Examples include a doubling response outside the available
choices (19), or an incompatible combination of onset and behavior after
shutoff (17). Counts overlap. For instance, a perfectly valid response
$\tau\dot z=x-z,\ h=z|z|$ starts with a flat tangent at zero, grows fourfold
on doubling and declines as soon as a pulse ends. None of our four families
can do this. A scientifically motivated claim of that kind should be
retained for potential family expansion. Forcing a name into the closest
equation can erase its distinguishing prediction.

### 2. Given equations, can Qwen make a reliable prediction?

This separate experiment supplied the response equations. Qwen had to
choose a stimulus and direction for the isolated system, then a measurable
feature and direction for the coupled system. Each row below has 28 requests
per condition, from seven different public questions, two seeds and two
label orders. The denominators in the cells count **completed** answers.
The original condition used low reasoning effort. The direct condition
disabled thinking. Both used the same messages, temperature 0.7, structured
output schema and 4,096-token cap.

| Comparison with a single proportional stage | Correct isolated claim, original | Correct isolated claim, direct | Original / direct truncated |
|---|---:|---:|---:|
| Two serial stages | No completed reply | 9 / 21 | 28 / 7 |
| Saturating reception | 19 / 21 | 14 / 28 | 7 / 0 |
| Same equation in different units | 21 / 21 | 0 / 19 | 7 / 9 |

In the last row $r=2h$ with the same gain and time constant, initial
state $r(0)=2h(0)$ and downstream readout $r/2$. The change leaves every
observable trajectory invariant under uniqueness of solutions. Across
the 13 routes the largest numerical disagreement was below
$3\times10^{-14}$ training SD. Detect equivalence algorithmically before
spending a measurement.

For the two nonequivalent contrasts the original condition gave 5 correct,
13 incorrect, 6 undecided and 40 truncated predictions of the fitted
training ordering in the frozen graphs. The direct condition gave 26
correct, 30 incorrect and 8 truncated. These 64 applications per condition
include reuse of public answers. Isolated success does not establish that
the predicted ordering survives feedback.

### 3. Which measurement policy helped?

Use the two nonequivalent contrasts on each of the eight frozen graphs.
A policy spends at most one measurement after ranking its suggested
measurements. The full menu searches more possibilities. Uniform sampling
and best of four are exact expectations over distinct feasible training
measurements, with replacement. Four draws match the maximum number of
LLM suggestions per comparison. They do not equalize inference cost.

| Training choice rule | Training measurements / 16 | Only one matches training | Validation measurements / 16 | Only one matches validation |
|---|---:|---:|---:|---:|
| Original Qwen, both direction checks | 4 | 2 | 4 | 2 |
| Direct Qwen, both direction checks | 9 | 3 | 5 | 3 |
| Original Qwen, runtime supplies directions | 8 | 4 | 4 | 3 |
| Direct Qwen, runtime supplies directions | 16 | 6 | 10 | 4 |
| One uniform measurement | 16 | 5.08 | 11.20 | 3.19 |
| Best of four random draws | 16 | 6.17 | 10.69 | 4.34 |
| Algorithm searches full menu | 16 | 5 | 16 | 8 |

The full menu ranked events by peak departure, integrated absolute
departure, or either extreme of effective duration. It scanned maxima,
minima and means over four windows scaled to the original time constant.
Its objective is separation. A larger separation does not ensure that any
model is close to the observation. On training, 14 of 16 predictions were
over twice the chosen tolerance apart, yet nine measurements missed both.
On validation six had that separation, eight matched one side, four both
and four neither. The number matching only one side on validation was two,
eight or five at 0.01, 0.05 or 0.10 training SD respectively. Of the
eight at 0.05, five favored the model with lower full validation NMSE beyond
the practical band, one was a near tie and two favored the worse model.
Report the measurement alongside full trajectories.

### 4. Do alternative equations improve forecasts?

Mean of the eight frozen graph scores, equally weighting the presentations.
Only the gain and mean delay of the changed response were locally refitted.
All other parameters and event initializations came from the existing
graphs. The first row reproduces the original reference. Each fitted row
uses the same starting multiplier of one, bounds of 1/4 to 4 and at most
36 least-squares evaluations per fit. Reported errors average post-start
normalized squared errors across all targets and all events.

| Response | Training NMSE | Validation NMSE | Lower / near tie / higher validation error vs refitted one stage |
|---|---:|---:|---:|
| Frozen, unchanged | 0.007668 | 0.006819 | 0 / 8 / 0 |
| One stage, proportional | 0.007654 | 0.006800 | reference |
| Two stages, proportional | 0.008507 | 0.008349 | 0 / 2 / 6 |
| One stage, saturation on entry | 0.046155 | 0.022853 | 0 / 0 / 8 |
| Two stages, saturation on entry | 0.044951 | 0.021779 | 0 / 0 / 8 |
| One stage, saturation on output | 0.046524 | 0.023406 | 0 / 0 / 8 |

Across the original 16 comparisons the refitted one-stage proportional
response led in 14, with two near ties. The earlier, exploratory graphs
added five wins and five near ties. Because the rest of each graph was
previously optimized around the incumbent, this is a **conditional
comparison of small revisions**. The results give no reason to change
the frozen selection. No claim about global fit optimality follows.

## What the diagnostic cannot determine

**Parameter uncertainty.** Repeating the training measurement at nearby
gain and delay values within each model's practical training band reversed
the ordering in four of 13 one-stage versus two-stage comparisons. One
came from the frozen graphs. There were no such reversals for the
proportional versus saturating comparison. In named canonical T2-easy,
the early maximum of $U$ on `train_005` originally favored a higher
prediction from one stage by 0.128 SD. Its sampled differences spanned
−0.015 to 0.267 SD. A common stricter band around the best fit gave
0.030 to 0.219 SD. Maximizing the worst-case gap under the original
separate bands changed this measurement to the early mean, with
0.018 to 0.130 SD across the sampled fits. This direction is stable on
that finite grid. Its minimum size is too small to guarantee that a
measurement can rule out either side at the stated tolerance.

**Where saturation acts.** Another response, $\tau\dot z=x-z$ with
$h=g\phi(z)$, gives the same three qualitative answers as saturation on
entry. It even has the same equilibrium at every constant input. At a
fixed $g,\tau$ the difference during a positive step is
$g A^2 q(1-q)/[(1+A)(1+Aq)]$, where $q=1-e^{-t/\tau}$. The largest
difference occurs at $t=\tau\log(1+1/\sqrt{1+A})$. A transient measurement
could therefore distinguish them. In the full models, of 13 placements
tested, nine validation measurements missed both and four could not be
made on the available schedules. Allowing either position left the prior
local proportional-versus-saturation decisions unchanged. A separate
training profile of $x/(1+k|x|)$ found $k=0$ best on all eight frozen
routes and three of five earlier routes among nine tried strengths.
The fixed choice $k=1$ samples just one amount of curvature.

**Scope and transfer.** The same implementation selects pathways by
dependence and sign, scales by training variation and indexes measurements
by relative time. It needs a graph in the project's numerical representation,
public role bindings, an identifiable stable affine response and a signed
downstream effect. It can decline to test a graph. It does not infer the
full physical meaning of a state or prove a unique realization.

As a positive control, `tests/test_latent_predictions_sensor.py` uses a
separate instrument with integrated power as the driver and a decreasing
voltage readout. It generates noise-free observations from an independently
integrated ODE with three training pulses and a fourth pulse of different
area and duration. The same fitter recovered the generating family with
each of the four possible generators. Against each of its three rivals, the
selected measurement singled out the generator in 12/12 training comparisons
and 10/12 on the new pulse. Both responses met the tolerance in the other
two. This is a deterministic implementation test with the truth in the
library, without an LLM. Transfer of the LLM's scientific judgments remains
an open question.

## Audit trail

* This is post-freeze development. T2 validation had already been seen in
  other studies. The main protocol preceded the answers. The additional
  controls were recorded in stages. Clarification and saturation placement
  were designed after the first proposals. All measurement choices were
  recorded before scoring the new validation comparisons. No test outcomes
  were used. The interactive report quotes only final answers.
* Qwen3.8-27B revision `37561816e66b5b9153b1b64c10968c18c1e6f4a0`
  produced 246 recorded responses including truncations. The two
  equation-based conditions account for 84 each, initial hypotheses for
  28 and paired reviews for 50. The journals report 738,475 tokens. One job exceeded
  its time limit and left a reservation with unknown use. Recovery preserved its 75
  completed replies and ran the remaining nine requests. The analysis keeps
  every incomplete response.
* The four main families used 52 local fits and 319 objective evaluations.
  The position control added 13 fits and 100 evaluations. Three of the
  65 fits reached a search boundary. No fitted candidate produced a domain
  warning in the recorded training or validation rollouts. The strength
  and nearby-parameter checks used training alone and cost extra.
* The first and supplemental protocol commits were `e9319faf` and
  `5681a379`. The study ledger begins with `098edc3999df`. The sealed
  measurement choices are `021064540e45` (equations), `8e9554ccf6be`
  (hypotheses) and `4135879559d0` (reviews). A reporting fix reuses
  the six original singleton comparisons for the paired-review denominator.
  It checks agreement on shared scores. It changes no receipt, fit or rule.
* The local report at `output/latent-predictions-20261224/review/REPORT.html`
  includes the quoted assumptions, every model and its fitted curves, the
  two data splits and the equivalent-coordinate control. Use **Inspect a
  single local match** and **Inspect a withdrawn prediction** for the two
  examples above. The five adjacent CSV files contain proposal and
  measurement details.

## Reproduce the experiment

Use the verified release and [hybrid training archive](PHASE_C_LATENT_HYBRID.md#reproduction)
in the original environment. The cohort glob below selects the requested study
population. Every decision thereafter uses the supplied roles, equations,
time scales and intervention schedules. Use a new output directory for
changed inputs. Weights, responses, generated reports and benchmark data
are outside Git.

```bash
set -euo pipefail
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
inp=output/connected-rehearsal-20261222/inputs
parent=output/latent-hybrid-20261224
out=output/latent-predictions-20261224
mkdir -p "$out"
python - "$parent" "$out" <<'PY'
from pathlib import Path
import json, sys
root, dest = map(Path, sys.argv[1:])
paths = dict(probe="sealed.json", early="algorithm-oss-qwen.json",
             recovery="archive-algorithm-oss-qwen.json",
             chain="archive-algorithm-oss-qwen.json")
pins = {k: json.loads((root/k/f).read_text())["artifact_sha256"]
        for k, f in paths.items()}
p = dest / "inputs.json"
if p.exists():
    if json.loads(p.read_text()) != pins:
        raise ValueError("Different training archive")
else:
    p.write_text(json.dumps(pins, sort_keys=True) + "\n")
PY
lp=scripts.latent_predictions
plan=$(python -m "$lp.stage" build "$out" "$parent" "$inp"/*_t2_*/proposer_prompt.txt | tail -1)
python -m "$lp.direct" build "$out" "$plan"
early=$(python -m "$lp.first" build "$out" "$plan" | tail -1)
fit=$(python -m "$lp.fit" "$out" "$parent" "$plan" --workers 3 | tail -1)
issued=$(python -m "$lp.forecast" "$out" "$parent" "$fit" --workers 3 | tail -1)
extra=$(python -m "$lp.composition" "$out" "$parent" "$fit" --workers 2 | tail -1)
near=$(python -m "$lp.nearby" "$out" "$parent" "$fit" --workers 3 | tail -1)
strength=$(python -m "$lp.strength" "$out" "$parent" "$fit" --workers 3 | tail -1)
placed=$(python -m "$lp.placement" "$out" "$parent" "$fit" --workers 3 | tail -1)
```

For a replay, use the five initial archived `calls.jsonl` files (and the later review journal below) in the corresponding
`jobs/*` directories. For a fresh experiment, each job directory contains
`plan.json`, `worker.py`, the required `*_worker.py` adapters and `run.sh`.
Only these public files belong on the GPU host. In a fresh directory
generate `SHA256SUMS` for those files using `shasum -a 256 plan.json *.py run.sh > SHA256SUMS`.
With the [existing ACES setup](PHASE_C_LATENT_HYBRID.md#reproduction) submit
`sbatch --parsable --time=HH:MM:SS --output=worker.log run.sh "$PWD"` once
inside each job directory. Allow for model startup and headroom beyond the observed 133 seconds
per maximum-length request. An independent
repetition need not yield identical tokens. Return each journal to the
corresponding local job folder. The audits check the model revision, exact
requests and receipt hashes. Preserve token-limit stops as failures.

```bash
a=$(python -m "$lp.stage" audit "$out" "$plan" | tail -1)
b=$(python -m "$lp.direct" audit "$out" "$plan" | tail -1)
c=$(python -m "$lp.first" audit "$out" "$early" | tail -1)
chosen=$(python -m "$lp.lock" "$out" "$fit" "$a" "$b" | tail -1)
guard=$(python -m "$lp.robust" "$out" "$chosen" "$near" | tail -1)
pairs=$(python -m "$lp.challenge" "$out" "$fit" "$extra" "$c" | tail -1)
clarify=$(python -m "$lp.clarify" build "$out" "$c" | tail -1)
```

The final command stages the sixth batch, the matched review in `jobs/clarify`.
Use its saved journal or follow the same transfer procedure for that batch.
Then finalize the training decisions.

```bash
answers=$(python -m "$lp.clarify" audit "$out" "$clarify" | tail -1)
amend=$(python -m "$lp.review_choice" "$out" "$pairs" "$answers" | tail -1)
```

Only now score the choices. The report and CSV files are in `$out/review`.

```bash
scores=$(python -m "$lp.evaluate" "$out" "$chosen" "$issued" "$guard" | tail -1)
mapping=$(python -m "$lp.challenge_score" "$out" "$pairs" "$scores" | tail -1)
book=$(python -m "$lp.evidence" "$out" "$scores" "$near" "$guard" "$strength" | tail -1)
checked=$(python -m "$lp.review_score" "$out" "$amend" "$mapping" | tail -1)
order=$(python -m "$lp.placement_score" "$out" "$placed" "$scores" | tail -1)
python -m "$lp.publish" "$out" "$book" "$mapping" --reviews "$checked" --placement "$order"
```

### Implementation map

* `stage`, `questions` and `first` prepare public questions. `clarify`
  computes minimal conflicts and creates the matched messages.
* `dynamics`, `fit`, `composition` and `readout` implement the equation
  changes and shared objective. `forecast` and `placement` issue rollouts
  with the original graph and public schedules.
* `measurement`, `selection`, `signatures` and `robust` separate a testable
  distinction from a label. `lock`, `challenge` and `review_choice` seal
  the choices before outcome evaluation.
* `evaluate`, `challenge_score`, `review_score` and `placement_score`
  compare the locked decisions with the data. `evidence` and `publish`
  build the interactive audit.

All modules are under `scripts/latent_predictions`. See the [original
protocol](PHASE_C_LATENT_PREDICTIONS_PLAN.md), [decoding controls](PHASE_C_LATENT_PREDICTIONS_CONTROLS.md),
[measurement controls](PHASE_C_LATENT_PREDICTIONS_SELECTION.md), [nearby fits](PHASE_C_LATENT_PREDICTIONS_SENSITIVITY.md),
[minimum separation](PHASE_C_LATENT_PREDICTIONS_ROBUST.md), [hypotheses before equations](PHASE_C_LATENT_PREDICTIONS_FIRST.md),
[clarification](PHASE_C_LATENT_PREDICTIONS_CLARIFICATION.md) and [saturation placement](PHASE_C_LATENT_PREDICTIONS_PLACEMENT.md).
