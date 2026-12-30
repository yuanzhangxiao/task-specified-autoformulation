# Discovering equations from scratch on 48 unfamiliar systems

30 December 2026 · [Preregistered comparison](PHASE_C_SCRATCH_TRANSFER_PLAN.md) · [Replay guide](PHASE_C_SCRATCH_TRANSFER_REPLAY.md) · [Version guide](PIPELINE_VERSIONS.md)

**Keep the December 28 reference frozen.** On 192 previously unseen input
schedules, the experimental successor reduced mean normalized mean squared
error (NMSE) by **4.73%**. Continuing the same fit with the deterministic
function library reduced it by **4.80%**. Both had the same fitting starts.
The study supports further function search. It provides no evidence of
an average advantage from the additional language call under this rule.

We registered a promotion rule before seeing the problems. It required
over 5% and 0.0001 improvement over the frozen hybrid and a lower mean
than the matched library, including after removing any one family.
The successor missed the first relative threshold and lost the second
comparison. Complete forecasts and preserved scientific checks passed.
The reference and the defaults are unchanged.

## Forecasts on unseen inputs

Astra supplied 48 new synthetic systems in 24 paired families. There
were eight systems in each of six groups, covering single measured
states, interacting measured states and one or several hidden states
with one or two measured outputs. The equations have 31 distinct
dependency graphs after allowing relabeling within each role. Every
procedure started with public descriptions, formal requirements and
training trajectories. None received a starting equation.

| Discovery procedure | Mean NMSE | Median across systems | Error in effect of A | Error in effect of B |
| --- | ---: | ---: | ---: | ---: |
| Frozen hybrid | 0.02987938 | 0.00988643 | 0.02432097 | 0.03670330 |
| Hybrid + deterministic function library | **0.02844437** | 0.00495641 | 0.02189305 | 0.03535699 |
| Experimental successor | 0.02846738 | 0.00495641 | 0.02195400 | 0.03536318 |
| Algorithm alone | 0.03080046 | 0.00887516 | 0.02411720 | 0.03966746 |
| Algorithm + deterministic function library | 0.02955263 | 0.00495641 | **0.02187855** | 0.03857671 |

Lower is better. Effects compare changes in output when only the
waveform of signal A or B changes. All five procedures had their
largest error on the same system, s09, with NMSE **0.204705**.
The median *paired change* was zero for all six comparisons below.
A shift of the median system score does not imply that half the
systems improved.

| First minus second | Mean change | Better / tied / worse | Material gains / losses | 95% family resampling range | Omit one family |
| --- | ---: | ---: | ---: | ---: | ---: |
| Successor − frozen hybrid | −0.00141200 | 19 / 24 / 5 | 16 / 1 | [−0.00231296, −0.00068367] | [−0.00147339, −0.00108730] |
| Successor − (hybrid + library) | +0.00002300 | 1 / 45 / 2 | 0 / 2 | [−0.00000271, +0.00006013] | [+0.00000926, +0.00002542] |
| (Hybrid + library) − frozen hybrid | −0.00143500 | 19 / 24 / 5 | 16 / 1 | [−0.00233886, −0.00069743] | [−0.00149740, −0.00111130] |
| Frozen hybrid − algorithm alone | −0.00092108 | 3 / 37 / 8 | 2 / 8 | [−0.00353506, +0.00065136] | [−0.00112131, +0.00025795] |
| Successor − algorithm alone | −0.00233308 | 18 / 22 / 8 | 14 / 6 | [−0.00532176, −0.00035986] | [−0.00259470, −0.00108062] |
| (Algorithm + library) − algorithm alone | −0.00124783 | 16 / 29 / 3 | 11 / 1 | [−0.00215211, −0.00051150] | [−0.00132174, −0.00091599] |

The successor improved over frozen in all three repetitions and after
removing any one family. Against the matched library the three changes
were +0.00003956, +0.00003004 and −0.00000059. The resampling range for
that contrast includes zero. The small disadvantage on this panel does
not establish that an LLM is harmful in general.

Initial sketches are a different decision. The frozen hybrid improved
over the algorithm alone in mean error, but that improvement reversed
when the filtered-polarity family was omitted. The deterministic
continuation helped even without any language calls, reducing mean
error by 4.05%. These observations give stronger support to searching
the existing library than to changing how we make initial proposals.

## Where the difference came from

The following breakdown is descriptive and was computed after scoring.
The three systems below were the only ones where the successor and
the matched library differed. All three did better than the original
frozen fit. The fair test of replacing a library opportunity is the
comparison between the final two columns.

| System and mechanism | Frozen hybrid | Hybrid + library | Successor |
| --- | ---: | ---: | ---: |
| s19 · Capacity and withdrawals | 0.0083130 | **0.0028316** | 0.0035097 |
| s34 · Competing intensities | 0.0010194 | 0.0002983 | **0.0002333** |
| s35 · Rate modulation | 0.0072195 | **0.0020058** | 0.0024970 |

**Trying a function can displace a better candidate even if the function
is rejected.** In s19 repetition 1 and s35 repetition 2, all three
proposed fits failed admission. Both successor runs kept the first
library fit. The library control used the three remaining opportunities
on its own candidates and selected a later fit, respectively the third
and fourth rate trials. The resulting penalties were 0.00185225 and
0.00144792. Together they account for **99.6% of the net difference**
across the 144 paired runs. This percentage describes a small net gap
with offsetting gains and losses.

Six runs actually selected a proposed function. They beat their own
frozen parents six times. Against the equal-budget library they won
three times and lost three times. The two gains on s34 used centered
softplus and a rescaled tanh. On s19, both selections used
`T*exp(-T**2)`. On s35, one used `log1p(T**2)` and the other
`exp(-T**2)`. T denotes a normalized argument chosen by the algorithm.

In the library control, 80 runs retained the frozen point, 23 kept
a refit of existing coefficients, and 41 selected a library term.
All 41 of the latter improved on their frozen forecasts. The 23
coefficient-only selections improved ten and worsened thirteen.
The largest system gain, s17, used the library's `asinh(T)` and
went from 0.021424 to 0.003663. The one material setback, s44, used
a coefficient refit and went from 0.011617 to 0.012521. Selection
depends on the training data. These groups do not estimate the effect
of forcing any one operation on a different set of problems.

## How much could the invitation rule change?

Only 24 of 144 runs received an invitation. Across the other 120,
the two continuations made identical predictions. This gives a
simple upper bound after scoring. For library loss L on each run
and fixed set I of invitations, nonnegative NMSE implies

```text
largest possible fractional improvement over the library
    ≤ sum of L on I / sum of L over all runs
    = 0.0002982041 / 0.0284443730
    = 1.0484%
```

Both sums in the numerical ratio have been divided by 144. Even
perfect prediction on every invited run would leave mean NMSE at
least 0.02814617 under this fixed rule. This bound concerns the
incremental language stage. The rest of the continuation can make
changes elsewhere.

The five highest-error systems never passed the test for a shared
rate correction in any repetition. The 72 runs that stopped there
accounted for 91.75% of successor forecast loss. The probe asks
whether one change to an existing equation, using inputs already
present in that rate, predicts a repeatable residual correction beyond
refitting coefficients. A failure to find one can reflect the graph,
the local approximation, or the training design. The results cannot
answer whether an unsolicited LLM proposal would have helped.

For a future matched study, protect the best deterministic alternative
and separately test a small, prespecified sample of declined invitations.
Match the added work with more deterministic trials and keep the same
admission checks. A new panel is needed for that prospective comparison.

## What was held fixed

Astra designed the systems, held the answers and scored the forecasts.
Orion ran construction and fitting. Both AI agents knew the earlier work. Neither
inspected any official benchmark outcomes for this experiment. The
[plan](PHASE_C_SCRATCH_TRANSFER_PLAN.md) was committed before Orion saw
the public packets. Astra committed the generator, hidden preparation,
claims, family structure and input profiles before simulating training
responses. Astra released future inputs only after verifying the complete
training lock. The single forecast submission preceded creation of the
192 reserved responses.

Each system had 12 exact trajectories, two prescribed signals, common
hidden preparation where relevant and explicitly supplied measured
starts. Half the systems had two measured outputs. The other half had
one. There were 36 nonnegative and 36 sign-unspecified target channels.
Two alternative waveforms per signal defined four future schedules on a
common time grid. The formal interpretation cited 120 requirements,
including 56 paths, 50 mediated routes, 12 negative paths and two
positive two-leg effects through a participant. No starting equation,
teacher coefficient, candidate trained elsewhere or pre-filled sketch
was available. The procedures do depend on a supplied interpretation,
public names and the fixed mathematical vocabulary.

All methods used the same generic search across systems. Their public
inputs determine model eligibility, numerical scales and fit diagnostics.
Opaque IDs only address files. Methods have no access to the custodian's
family and stratum assignments. No rule tests a benchmark identity. The
[December 28 release](PHASE_C_VERIFICATION_REVISION_FREEZE.md) provides
the frozen procedure. A single provider and the same draw within each
repetition isolate the continuation. This compares a frozen algorithm
with **fresh GPT-OSS-120B sketches**, since previously unseen systems
could not have archived Qwen answers.

1. The **algorithm-only** condition builds and revises graphs without
   language proposals. The **frozen hybrid** also invites four initial
   graph sketches. Both use fixed-order deterministic graph revision, with up to 40
   initial starts and 20 revision starts.
2. The **library** continuation and the **successor** both take the
   identical frozen parent for each repetition. They attempt a numerical
   refit and deterministic functions as allowed by the rule, then check
   whether training evidence warrants another search. The algorithm
   supplies the site, arguments, coefficients, solver, scientific
   checks and selection. The only language feedback turn is for
   candidate functions.
3. The budget-matched library continues with deterministic candidates.
   The successor can spend those same slots on LLM proposals. The
   deterministic parent also has its own library control. Each
   continuation gets at most seven starts. One start allows at most
   108 objective evaluations. No policy ranks repetitions, pools fitted
   coefficients or averages curves.

There were 48 algorithm-only fits and 144 hybrid fits. The 11 labels
per system comprise the two deterministic conditions and three
repetitions of each hybrid condition. All 528 decisions were replayed
in reverse job order with the same training lock. All 2,112 open-loop
forecasts passed grid, initial measurement and domain checks, with
**zero persistence fallbacks**. A pre-scoring comparison initially
confused two different checkpoint IDs with different predictions in
40 no-invitation pairs. We [corrected the identity check](PHASE_C_SCRATCH_TRANSFER_REPLAY.md#pre-scoring-identity-check)
and reverified every original file by raw SHA-256. No fitted point,
forecast byte, or scoring rule changed.

Each target's mean squared error after the start is divided by its
training population variance including starts. Targets and schedules
receive equal weight. Repetition losses are averaged within a system,
then the systems are averaged. The median and worst error are across
the same 48 system means. A material change must exceed both 0.0001
and 5% of the comparator's error. The uncertainty ranges are paired
percentiles from 20,000 whole-family resamples with seed 30122026.
They describe sensitivity to this designed roster.

## What the language model actually did

Of 576 initial requests, **278** produced a parsed sketch, 252 reached
the 1,760-token limit and 46 failed the description check. A parsed
sketch can still fail downstream. Twenty-two of 144 runs had no parsed
sketch at all. Every attempt counted. The server reported 709,121
reasoning tokens within 916,852 completion tokens in this stage. This
is evidence about the chosen provider settings, with no comparison
against a larger limit.

In total, 4,610 of the 5,532 initial hybrid starts came from the
deterministic constructor, 722 from sketches and 200 from edits to
sketches. Initial proposals compete for the same starting budget.
Comparing these two initializations measures the choice of what
to fit under the cap, including any displaced deterministic starts.

The algorithm opened a function turn **24 times on nine systems**.
Seven systems reached it in all three repetitions, one twice and
one once. Twelve calls came from the first test for a missing shape
and twelve after rechecking the library fit. Across the other 120
pairs, the 72 without shared rate evidence, 17 already accurate, 13
without a repeated advantage, 10 adequate after library fitting and
eight with unresolved optimization had identical continuation
forecasts under the two equal-budget policies.

| Stage on invited runs | Count |
| --- | ---: |
| Completed responses | 24 of 24 |
| Replies with at least one parsed operation outside the initial library | 23 |
| Parsed expression positions | 61 of 72, with 37 distinct normalized forms |
| Already in the library | 11 of 72 |
| Replies with eligible directions and actual proposed starts | 17 |
| Joint fits of proposed operations | 51, spanning 21 distinct forms |
| Proposals passing admission checks | 10 fits on six runs |
| Proposed operations selected | Six runs on three systems, five distinct forms |

The arithmetic here counts normalized expression strings and
implementation checks. Algebraically equivalent forms can be written
differently. For example, changing the scale inside tanh may have the
same effect as changing an existing argument coefficient. No claim of
new physical laws follows from a new string. Rejection reasons overlap.
Of the 51 fitted proposals, 38 failed the improvement threshold, 37
failed the worst-event guard and 29 failed a companion check.

## Effort and scientific checks

| Method | Runs | Initial starts | Graph revision starts | Function-stage starts | Objective evaluations | Training NMSE | Full formal support |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| Algorithm only | 48 | 1,840 | 200 | 0 | 140,007 | 0.040243 | 43/48 |
| Algorithm + library | 48 | 1,840 | 200 | 88 | 143,929 | 0.038889 | 43/48 |
| Frozen hybrid | 144 | 5,532 | 480 | 0 | 380,670 | 0.039216 | 130/144 |
| Hybrid + library | 144 | 5,532 | 480 | 299 | 392,785 | 0.037562 | 130/144 |
| Successor | 144 | 5,532 | 480 | 299 | 392,720 | 0.037574 | 130/144 |

Columns show logical costs of running each method. The common parents
were physically shared. The two hybrid continuations had exactly the
same number of starts in every pair. The extra evaluations were 12,115
for the library and 12,050 for the successor. The difference reflects
optimizer stopping. The successor additionally used 24 language calls.
A comparison with stopping at the frozen parent alone cannot isolate
the language contribution.

The client recorded 600 distinct response IDs, no HTTP retries and
no unknown deliveries. The service reported 1,384,972 tokens on the
initial stage and 64,349 on the function stage. Collection took
13,034 and 130 seconds respectively. Fitting and checkpoint accounting
recorded 12,087 aggregate CPU seconds across both initializations and
all continuations, with at most six single-threaded study workers.
This excludes the independent reverse verification, scoring and
testing. Collection and fitting overlapped.

The algorithmic graph step increased the number of supported hybrid
fits from 120 to 130. Ten formerly incomplete fits reached support,
six from unresolved and four from conflicting. The deterministic
condition moved from 38 to 43. Across the 144 hybrid runs, all three
final methods had 130 supported, 11 unresolved and three conflicting
representations. The function step changed **no individual claim
status** across these comparisons. In each hybrid condition 343 of 360
cited claims passed, 14 were unresolved and three conflicted. Each
hybrid condition produced forecasts for all 576 requests, of which
520 came from formally supported models. These checks concern the supplied formal reading.
They cannot identify physical hidden variables or certify the truth of
the mechanisms.

## Independent verification

The [custodian's score summary](../output/astra-scratch-transfer-20261230/REPORT.md)
and the [second calculation](../scripts/scratch_transfer/recount.py)
used separate implementations. They agreed on all 528 records,
2,112 schedule scores, 3,168 individual target errors, 2,112
controlled pair errors, formal coverage and the six registered
comparison counts. The largest absolute numerical difference was
1.12 × 10⁻¹⁶ or less. All 144 family omissions and twelve resampling
endpoints also agreed to that precision. No system was excluded.

The [interactive report](../output/orion-scratch-transfer-20261230/report/index.html)
contains all 48 sets of curves and equations. Each repetition menu
is numbered from 1, corresponding to the stored suffixes s0, s1, s2.
Open s17 to see a library gain, s34 for a proposal gain, s19 and s35
for displaced fits, and s09 for the largest remaining error. The report,
CSVs and source records are local study artifacts excluded from Git.
The data are synthetic and clean. This study does not address noisy
observations, an independent human reading of the science, other
LLMs, or transfer to any specific empirical system.

### Reproduce the post-scoring diagnostic

With the two verified analysis files in place, the following calculation
reproduces the invitation bound and decomposition. It never fits
a candidate or changes the forecasts.

```python
import json
from pathlib import Path
from statistics import mean

root = Path("output/orion-scratch-transfer-20261230/analysis")
fits = json.loads((root / "training.json").read_text())["cases"]
scores = json.loads((root / "recount.json").read_text())["cases"]
rows = []
for system, record in fits.items():
    for key, fit in record.items():
        if not key.startswith("successor."):
            continue
        old = key.replace("successor.", "library.")
        loss = scores[system][old]["nmse"]
        delta = scores[system][key]["nmse"] - loss
        assert fit["invitation"] or delta == 0
        assert fit["extra_starts"] == record[old]["extra_starts"]
        rows.append((loss, delta, fit))

ceiling = sum(loss for loss, _, f in rows if f["invitation"])
print("Best possible fraction", ceiling / sum(loss for loss, _, _ in rows))
print("Actual paired change", mean(change for _, change, _ in rows))
changes = [v for _, v, f in rows if f["source"] == "proposal"]
print("Selected, better, worse", len(changes), sum(v < 0 for v in changes),
      sum(v > 0 for v in changes))
left = [v for _, v, f in rows if f["source"] != "proposal" and v]
print("Other differences", left)
```

### Registration and replay digests

The [replay guide](PHASE_C_SCRATCH_TRANSFER_REPLAY.md) describes how
to check the original requests, decisions and forecasts without new
language calls. Use the study code at `58392e43`. The original environment
used Python 3.12.16, NumPy 2.3.5 and SciPy 1.16.3. The registration at
`f86a297a` has raw SHA-256
`a8d7cc33d658a60f0f51c40cd111ab48fb33e19d872b0ad1461acae244cacab0`.
The generator and case design commitment is
`9c736c1cf53dbdc06725adb42067776f9d6dd405b31ee93cdc6ec1bf9da40033`.

Names ending in `_SHA` refer to raw file bytes. Names ending in
`_PIN` refer to the verified `artifact_sha256` field. Use the original
sealed files to replay the draws. The commands below only set shell
variables. They do not call the service.

```bash
P=output/astra-scratch-transfer-20261230
R=output/orion-scratch-transfer-20261230
REFERENCE_FILE="$P/reference.json"
MANIFEST_SHA=d44ccb594c5af8099fce87cd2f0bab0eb9942e796cb6d3546442e1dab4db06ca  # $P/manifest.json
ENROLLMENT_PIN=f54c531f6f3ab1089601eca79130a2cf543fa66a5fc3f67631592f8a9e030367  # $R/enroll.json
INITIAL_BUNDLE_PIN=71242366ddeb7594a8b332afd275429a382c33cb23e87da11202dda711e7cd01  # $R/transfers/initial/bundle.json
INITIAL_RECEIVED_PIN=cd057cbf6508d06c3c79cc6fca09a6b1db9b88713f0d18a95c5ec56ab39aeda9  # $R/transfers/initial/received.json
SCREEN_PIN=a2cb18e01f09169ee06558ca714af37e53dcfe333c0eddb7b31568cf4931cbd2  # $R/screen.json
FUNCTION_BUNDLE_PIN=8fd9c316e4472d13e52efae6b07c1f763ba49df63c95fa3f9a060e72c39843f5  # $R/transfers/function/bundle.json
FUNCTION_RECEIVED_PIN=9cf678e677d569bf4167e2a5663a4d8d1a45bd8af7d78693332433e112a0d787  # $R/transfers/function/received.json
TRAINING_PIN=ad93d045f1e2d2c20a2e2fdb895c5849b656bcea7c4b14a648c70b76f5aa1f52  # $R/training/lock.json
TRAINING_SHA=d336933daad9bd1bd0cc97b16518f29847d732c4f9887c0480a8e3650bd4c05e  # $R/training/lock.json
SCHEDULES_SHA=2258a1ddf94d23e557f9ee899fd4fd68ef3659a410488d2c2bdac243a9d5b298  # $P/schedules-release.json
EVIDENCE_PIN=ded0c27b64b51a6d87d6d1dae25fa0502d24f988f331da593fa4806654049006  # $R/analysis/training.json
FIRST_PASS_SHA=6ce88e712cd432a8285d748c10d508c5f6124f3e3e43c9c2ba2a2e1e2038c9ef  # $R/first-pass-raw.json
SUBMISSION_PIN=313b89d53be30303f1e5a0a8dc0f38fd263413d709dfeb8f4246c8e1cc728b6e  # $R/issued/submission.json
ISSUED_SHA=930478c6ff6a6894bbfdba89043329eb424e49a9a9a709410e77af37527ef514  # $R/issued/lock.json
REFERENCE_SHA=de32042834d25b10f07f6a7a7b9509d4e4bfa65832b2eb7ffe78dcc2d70fb926  # $P/reference.json
SCORES_SHA=3cded9afd99b8127d9da59b02af33eadcb992da364f6baed3961b73f22174273  # $P/scores.json
RECOUNT_PIN=346760d1346f33cd24f01d5982ee81726f6a0936b881e89d9e5b4e9fc75db957  # $R/analysis/recount.json
REPORT_PIN=98202333cc5bed8e0164d196f4c2cd55c92f1ebc5d31eaf44b107165392a7f99  # $R/report/manifest.json
```
