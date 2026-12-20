# Automatic graph construction and the two insulin peaks

20 December 2026 · Development rehearsal on the 28 public training packets

**All four variants previously served by a reference now have numerical
forecasts from a constructed ODE.** These are model hypotheses. The mechanism
assessment remains open. The graph that worked well on the two anonymous
balance tasks was substantially more reliable than the feedback graphs on
the other two tasks.

## What ran

Every fitting call received one public prompt and a complementary set
of training rows. No prior fit, named counterpart, simulator, manually chosen
driver, intervention, peak count or target time entered construction. The
earlier policy ran from scratch too. The analysis compared its predictions to
the archived study only after the new decisions were fixed.

The [public projection](PHASE_C_AUTOMATIC_GRAPH_PROTOCOL.md) requires explicit
mathematical roles and consistent channel, initialization and domain
information. The [public panel](PHASE_C_PUBLIC_GRAPH_PANEL.md) proposes a
balance with hidden stores or signed feedback when appropriate, and can
revise two-output pulse responses. The [shared choice](PHASE_C_SHARED_GRAPH_CHOICE.md)
checks an additional lagged inhibitor or compact coupled loop when eligible.
Its decisions use one fixed set of fitting rules. Preserve a separate
assessment for the original hypothesis and report any new mechanism as
unresolved. Only simulation failure triggers the numerical fallback order.

The vocabulary, equation templates and priorities are designed by people.
They were motivated by previous development errors. No LLM call is needed
here. The constructor is conditional on mathematical structure. It still
has limited coverage of ordinary language and unfamiliar dynamics. See
[related synthetic systems](PHASE_C_GRAPH_TRANSFER.md) for tests of changed
names, units, time scale, dynamics and wording.

## What improved

Use four disjoint omissions of complete events in each packet. The model
receives only starts, time and allowed forcing histories at prediction.
Score all later samples by squared error divided by that output's fitting
variance. Average over time within target, equally over targets, then equally
over requested events. Duplicate descriptions are included for a consistency
check. They do not supply independent replications.

| Development policy | Events | Mean NMSE | Median | Worst |
|---|---:|---:|---:|---:|
| Earlier forecast-all procedure | 408 | 0.104774 | 0.007760 | 2.637 |
| Public panel | 408 | 0.082249 | 0.005323 | 3.674 |
| **Shared training choice** | **408** | **0.070942** | **0.003333** | **3.674** |
| Protect every previous comparison | 408 | 0.071881 | 0.004459 | 3.674 |
| Use the new alternative whenever available | 408 | 0.047189 | 0.003278 | 2.551 |

The primary rule improves mean error by 32.3%. Of the 128 affected forecasts,
119 improve and eight regress by more than $10^{-10}$ NMSE. One difference is
within roundoff. The other 280 are identical. With equal weight per packet
the mean falls from 0.095425 to 0.064614. The last row is informative about
selection errors. It cannot replace the prespecified primary result.
On the related synthetic systems, unconditional replacement would sacrifice
two much better earlier models.

| Public variant | Earlier | Shared choice | Use alternative when available |
|---|---:|---:|---:|
| Anonymous balance, easy | 0.044295 | 0.0000172 | 0.0000172 |
| Anonymous balance, hard | 0.102739 | 0.0000172 | 0.0000172 |
| Unfamiliar device, hard | 0.846804 | 0.697826 | 0.396106 |
| Same device, opaque wording | 0.846804 | 0.697826 | 0.396106 |
| T2 hard | 0.060436 | 0.005755 | 0.005755 |
| T2 hard, anonymous | 0.062120 | 0.005755 | 0.005755 |
| Perturbed T2 hard | 0.254438 | 0.012182 | 0.009917 |
| Perturbed T2 hard, anonymous | 0.074370 | 0.009917 | 0.009917 |

The two balance tasks use the same numerical system with different auxiliary
availability. Both selected a three-state balance without those auxiliary
histories. The hard device improved on 12/16 requests in each wording. Its
worst regression was a sustained negative input (1.416 to 3.674). Here
fitting error plus the response to small perturbations selected a loop with
an unreliable phase response. The alternative had NMSE 0.084 on that event.
One negative pulse defeated even the alternative (2.551). The 64 previously
uncovered requests include 56 improvements and all eight substantive losses.
Prediction coverage alone misses these failures.

## Why the T2 curves changed

The [compact constructor](PHASE_C_CLOSED_RESPONSE.md) combines delayed transport,
a level response, a response to the rising part of the first fitted right hand
side, and delayed return coupling. It substitutes the first equation into
the second. Future observed glucose cannot enter an insulin forecast. The
search explores the transport order and the destinations of other input
paths. It compares predicted timing, valleys and intervention differences
using fitting records only.

For scoring, use the direction of the largest observed excursion after the
pulse begins. At 2% prominence, require a local peak exceeding both 2% of
the larger of excursion range and fitting SD, and four times a robust
roughness estimate. Count a trajectory as informative if it has such a
peak and its range is at least 0.05 fitting SD. Require the same number of
peaks and matching ordered and dominant times to within the larger of two
sample intervals and 5% of the remaining duration. Scores at 1% and 5%
are available separately. This checks timing and count. It does not guarantee
accurate peak height.

| Canonical T2-hard, omitted events | Earlier | Shared choice |
|---|---:|---:|
| Glucose passes | 9/11 | 11/11 |
| Insulin passes | 0/11 | 10/11 |
| Two-peak insulin passes | 0/4 | 3/4 |
| Mean absolute dominant glucose timing error | 10.36 min | 2.00 min |
| Mean absolute dominant insulin timing error | 28.45 min | 2.18 min |

The 11 are informative meals among 16 scored events in each packet. Both
anonymous and named perturbed variants passed 11/11 glucose checks, but
insulin passed 8/11 and 6/11, respectively. The difference arose at
replacement, where the earlier models differed. Check this before claiming
invariance to names.

| Canonical event 015 | Glucose maximum, minutes | Insulin maxima, minutes |
|---|---:|---|
| Observed | 68 | 41, 101 |
| Earlier fit using all 16 | 57 | 66 |
| Revised fit using all 16 | 68 | 44, 98 |
| Earlier forecast with the group omitted | 57 | 61 |
| Revised forecast with the group omitted | 70 | 101 |

The all-event graph has eight states and 18 estimated quantities. On the 16
fitting events its mean NMSE is 0.003655, and both targets pass 11/11.
The omitted fit lacks any nonzero value of the second input. Two admissible
positive gains leave all fitting trajectories unchanged, while predicting
one or two insulin peaks for this request. See the
[construction and proof](PHASE_C_UNEXCITED_PATHS.md). It would be invalid
to choose the second gain from the omitted measured response.

## Reproduce

For a fresh public directory with `proposer_prompt.txt` and `train.json`,
fit once and pass a list of input-only requests with `time`, `inputs`,
`initial`, `covariates` and `auxiliaries`.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m scripts.graph_choice fit --root "$FIT" "$PACKET"
python -m scripts.graph_choice predict --root "$FIT" --out "$FORECAST" "$REQUESTS"
```

For the 28-packet rehearsal set `P` to the public directory, `B` to a fresh
output directory, and `OLD` to the archived [earlier study](PHASE_C_ALL_FORECASTS_RESULTS.md)
for the independent audit. Repeat these commands to resume. Keep the code
and numerical environment fixed.

```bash
python -m scripts.graph_panel.panel --root "$B/fresh" --workers 5 "$P"/*/
python -m scripts.graph_panel.freeze --root "$B/fresh" --out "$B/fresh-issued" --workers 5 "$P"/*/
python -m scripts.closed_response.study --root "$B/closed" --workers 4 "$P"/*/
python -m scripts.graph_choice.study --root "$B/joint" --base "$B/fresh" --compact "$B/closed" --workers 4 "$P"/*/
python -m scripts.graph_choice.score --root "$B/joint" --base "$B/fresh" --compact "$B/closed" --out "$B/joint-results" "$P"/*/
python -m scripts.graph_findings.verify --root "$B/joint" --base "$B/fresh" --compact "$B/closed" --forecasts "$B/fresh-issued" --previous "$OLD" --out "$B/ode-replay" --workers 4 "$P"/*/
python -m scripts.unexcited_paths --source "$B/closed" --root "$B/sensitivity" --workers 2 "$P"/*/
python -m scripts.graph_report --root "$B/joint" --base "$B/fresh" --results "$B/joint-results" --verify "$B/ode-replay" --sensitivity "$B/sensitivity" --examples docs/PHASE_C_GRAPH_FIGURES.json --out "$B/report" "$P"/*/
```

The optional figure guide supplies display labels and examples to the report
only. Omit both `--examples` and `--sensitivity` for an unrelated public panel.
The report includes CSV and model exports and works offline.

All 408 earlier predictions, method identities and scientific reviews
reproduced exactly. A separate adaptive integration of 492 graph/event
combinations (including alternatives and full fits) differed by at most
0.00000646 fitting SD. Repeating the run reproduced the original receipts.

| Record | SHA-256 |
|---|---|
| Decisions | `39d44b9ea0a8c93ba98a9191ff62e2462de9c2d605b83d6ed755966e74ac4be6` |
| Predictions | `ffa9769490688ec1d4ddee7dd77796e6825eba00fa095d9e5efeab0069592ac0` |
| Scores | `5f767c02b68cfee0ab4223abb946c17a4564d7c0cc50981ac972c4b0958bbd04` |
| Verification | `ec23476bdc4e6a9402fcf97bb2e8bc8a56e5755d14de54f613ab19e99bc3ab8d` |

These are earlier-error-informed development comparisons with unequal
search budgets. The official validation and test sets remain closed.

## Follow-up experiments

The [input grouping study](PHASE_C_COMMAND_EXTRAPOLATION.md) checks whether
a good result depends on training with a similar input. The [downstream
diagnostics](PHASE_C_GRAPH_FOLLOWUP.md) compare the same trajectories
after term deletion, graph selection and timing changes. Compensation
between errors makes a single change in NMSE insufficient to establish
that the model reproduced the observed number of peaks.

## From a new public packet to a forecast

A single training call takes a directory containing only
`proposer_prompt.txt` and `train.json`. Prediction takes a list of requests
containing `time`, `initial`, `inputs`, `auxiliaries` and `covariates` as
defined by the public interface. Use empty maps for unused roles. Do not
include any target history beyond the prescribed initial values. The
training command has no argument for a task name or family and never
needs the comparison archive. For the mechanism and sign constraints it
can interpret, it uses the public text. The parser, families and search
budget still limit what the program can express.

| Phase | Automatic decision | Evidence recorded |
|---|---|---|
| Interpret | Bind symbolic roles to supplied channels and check them against the public schema. | Requirements understood, uncertainty and reason for refusal |
| Construct | Use the established constructor and propose additional compatible balances, signed feedback loops or coupled responses. Search graph assignments and estimate parameters anew. | Alternative equations, initial conditions, fitting records and warnings |
| Screen | Reject numerical failures, check active edges and sampled domains, and measure intervention responses, timing, peak count and level errors. | Per-event diagnostics, including failures |
| Choose | Compare competing whole models on fitting data under the [fixed rule](PHASE_C_SHARED_GRAPH_CHOICE.md). | Primary and alternative graphs, original scientific review |
| Optionally revise | Detect an exact matched intervention, hold shared dynamics fixed and fit competing direct and delayed gains with separate output and response constraints. | [Before and after](PHASE_C_GRAPH_INPUT_GAINS.md) and every rejection |
| Forecast | Seal the training decisions. Integrate using only starts and given signals. Use the recorded numerical fallback order if necessary. | A trajectory or explicit failure, method, warnings, and a separate scientific assessment |

Use the commands above without a switch for the primary study. To test
the later protected refit, choose a new directory for `FIT` and pass
`--protect-inputs` on **fit**. The same **predict** command detects the
recorded procedure. The selected trajectory for a request is in
`attempts[methods.selected].predicted`. A numerical trajectory alone never
settles the mechanism question.

### Which follow-ups changed the conclusion?

* The [term deletion experiment](PHASE_C_GRAPH_ATTRIBUTION.md) explains
  why the two peaks are useful. On one full fit, deleting a term reduced
  insulin NMSE but lost a peak. Retain the peak and intervention checks.
* The [same family's indistinguishable gains](PHASE_C_UNEXCITED_PATHS.md)
  show why the one nonzero input needs its own experiment. The
  [protected refit](PHASE_C_GRAPH_INPUT_GAINS.md) uses the effect when
  available without estimating it from a held-out outcome.
* Extra fits for [command selection](PHASE_C_GRAPH_COMMAND_SELECTION.md)
  helped on one split and hurt on another. [Restricting the moving
  coefficients](PHASE_C_ORION_RESTRICTED.md) preserves unforced behavior
  by construction. The additional speed edit was inconclusive. Keep these
  studies separate from the primary result.
* [Channel renaming](PHASE_C_GRAPH_RENAMING.md), [checking all possible
  bindings](PHASE_C_GRAPH_BINDINGS.md) and [conditioning on a fixed
  input](PHASE_C_CONSTANT_INPUT_PREDICTION.md) distinguish parser failures from an
  inability to learn a forcing effect. See also the [new mathematical
  systems](PHASE_C_GRAPH_TRANSFER.md) and [separate oscillator
  control](PHASE_C_ORION_PROBE.md). They test limited transfer.
* A subsequent [signed feedback experiment](PHASE_C_DEVICE_FAMILY_RESULTS.md)
  tests expanding an equation library with and without changing graph
  edges. Internal omissions can now affect the second proposed term or
  select a complete-data procedure in that separate route. The 408
  outer forecast requests in this report remain development diagnostics.
  Their outcomes did not select the model used to predict them.
