# Forecast every event and allow an unresolved scientific conclusion

20 December 2026 · Development study · [Procedure](PHASE_C_ALL_FORECASTS_PROTOCOL.md) · [Paper experiments](PHASE_C_PAPER_ABLATIONS.md)

**Return the curve, its source and its limitations.** Across the 28 familiar
public training variants the procedure produced all 408 requested trajectories,
including 200 previously withheld. It preserved all the original scientific
reports. A separate numerical reference supplied 64 predictions where the
system could not interpret the public specification. The reference is useful
for forecasting and carries no claim of mechanism compliance.

| Earlier availability and current source | Events | Mean NMSE | Median NMSE | At most 0.10 |
|---|---:|---:|---:|---:|
| Previously issued, current graph choice | 208 | 0.03101 | 0.00296 | 193 |
| Previously withheld, graph available | 136 | 0.05035 | 0.00898 | 126 |
| Previously withheld, reference only | 64 | 0.46016 | 0.50569 | 28 |
| **All requests** | **408** | **0.10477** | **0.00776** | **347** |

The 200 additions averaged 0.18149, with 154 at or below 0.10. The earlier
registered predictor averaged 0.03128 on the 208 it issued. The small change
on that same subset is due to training-selected revisions on 16 requests.
The higher all-event mean also includes harder cases. Using 0.10 as a
descriptive threshold never suppresses a forecast.

On the **same 408 requests**, the filtered linear reference alone averaged
0.15039. The mixed procedure reduced mean loss by 30.3% on this panel.
Of the 344 graph forecasts, 251 beat that reference and 93 did worse.
The other 64 used the reference itself. Averaging each of the 28 task means equally
gives 0.09542 for the mixed procedure, with 22 task means at or below 0.10.
These variants share data and scientific assumptions. The suite has been
used in development, and official validation and test data stayed closed.

## What was run

The public training data contain 408 requests across 28 task variants.
Each variant is split into four groups. Each event is omitted once, before
the original search, fitting, diagnostic refitting and revision. The request
can contain the time grid, measured initial outputs, supplied inputs, auxiliary
histories and fixed quantities. The rollout reads no later target values.
When auxiliary histories are supplied, this is conditional prediction. It
does not establish what would happen with only the external inputs known.

All 112 fits for the omission experiment and 28 full-training decisions were
regenerated from scratch. All 140 matched the archived parent digests.
The full-training models do not contribute scores to this 408-event panel.
The archived forecasts served as a reproducibility check after the new
predictions were locked.

The original release made 57 of 112 fits available for forecasting, 18 with a
warning. A single fit can cover one, two or four omitted events. This explains
the earlier 208 forecasts, including 72 warnings.

| Earlier decision | Full-training fits | Fits for omitted groups | Requested events |
|---|---:|---:|---:|
| Passed | 10 | 39 | 136 |
| Issued with a warning | 7 | 18 | 72 |
| No supported interpretation | 4 | 16 | 64 |
| Missing input variation or matched contrast | 0 | 16 | 64 |
| No eligible fit | 7 | 23 | 72 |
| **Total** | **28** | **112** | **408** |

The numerical branch retains an executable original, with a revision selected on
training events when protection of the other outputs can be verified.
When the earlier procedure withheld a forecast, the numerical branch
replays available fits and checks optimizer checkpoints on finer grids.
It can spend an additional fitting budget where the original search stopped early.
A final alternative is a separate linear combination of filtered supplied
signals, permitted starts and elapsed-time responses, selected by internal
event omission. Its inputs come from the data roles when the prompt cannot
be interpreted. The procedure does not claim that this reference satisfies
the prose. A constant prediction from the measured start remains the last
resort.

The [protocol](PHASE_C_ALL_FORECASTS_PROTOCOL.md) gives the exact order,
operator family, budgets and scoring conventions. The [command-line
entry point](../scripts/forecast_all/__main__.py) takes a public packet
for fitting, followed by a separate request with no outcome trajectories.
It preserves the existing scientific report alongside every numerical output.

## Why issue the forecasts that lack intervention evidence?

A forecast can look good and miss the entire effect of a new input.
An automatic scan found eight cases where an input that had stayed constant
during fitting changed in an omitted event. All eight event NMSEs were below
0.10. Resetting just that input changed no predicted output by more than
7.7 × 10⁻¹⁰ in its native units. No exact control had been omitted in the
same group as the intervention.

The [supplementary experiment](PHASE_C_HELD_INPUT_PROTOCOL.md) then
withheld the intervention and all matched controls together before repeating
construction and fitting. The scan examined every packet without target
values after initialization. It chose the infusion event `train_015` and
control `train_003` in the eight T2 variants. All 16 resulting forecasts
scored below 0.10. The same fitted model forecast both events in each variant.
The input had zero variation across all 14 fitting events. Every model
flagged this at forecast time.

### Canonical named T2-hard

| Quantity | Measured | Trained without both | Trained with both |
|---|---:|---:|---:|
| Infusion event NMSE | — | 0.08216 | 0.06182 |
| Control event NMSE | — | 0.08778 | 0.06405 |
| Difference in insulin at 44 min (pmol/L) | +15.992 | ≈0 | +15.883 |
| Difference in glucose at 85 min (mg/kg) | −1.347 | ≈0 | −1.113 |
| Relative error of the insulin difference curve | — | 1.000 | 0.344 |
| Relative error of the glucose difference curve | — | 1.000 | 0.439 |

Relative error divides the Euclidean norm of the difference-curve error by
the norm of the observed difference from the first sampled input change.
Both columns use the same scales for NMSE. In the 14-event fit, insulin
alone scored 0.10389 on the infusion event. The two-output average concealed
some of this error. The 16-event result measures **in-sample recovery**.
Its glucose minimum came at minute 68, 17 minutes early. The comparison
changes the fitting evidence and can change the resulting graph. It does
not isolate the effect of a single optimizer step.

When the input always equals a constant $b$, a term $\beta(u-b)$
vanishes at every fitting time. Within a family where its coefficient is
independent, any value of that coefficient gives the same fitting predictions.
A numerical convention for an unseen input cannot settle that ambiguity.

In the four hard variants all other supplies agree. In the four easy variants
two supplied histories differ. For example, the 14-event named canonical
easy model predicted a glucose difference of −1.637 mg/kg at minute 85.
Resetting only the administered input left that prediction unchanged.
The other supplied histories accounted for it. The corresponding predicted
insulin difference at minute 44 was −0.181 pmol/L.

Even the in-sample fits differ across presentations. In perturbed T2-hard
the anonymous version predicts +15.084 at minute 44 and the named version
predicts +0.203 against +15.191. The former used a protected revision and
the latter an unconfirmed fit. The anonymous prompt requires a **delayed**
path from the first input to the primary output. The named prompt asks for a
causal meal path and leaves the delay open. The two initial anonymous graphs
route the meal through a memory state in the glucose equation, while the named
graphs use a direct term. A controlled ablation must separate that difference
in requirements from changes in names, candidate selection and recovery.

## What a complete score reveals

The 90th percentile NMSE is 0.32804. The worst event, `train_005` in
perturbed named T2-hard, scores 2.63720 under a saved, unconfirmed fit
and 0.91861 under the reference. Its two target NMSEs are 2.29288 and
2.98152. The main result retains the issued curve. Selecting the lower
error after seeing an outcome would invalidate a forecast comparison.

* All targets scored at most 0.10 on 339 events. Of the 356 events with a
  measurable excursion on every output, 254 matched all peak magnitudes
  and times and 242 also met the per-target NMSE threshold.
* Across informative pairs forecast together by the same model, 340 of
  472 pair–output comparisons passed the waveform and extremum checks.
  With other supplied histories fixed, 55 of 138 passed. These counts can
  reuse an event. The [definitions](PHASE_C_CROSS_RESPONSE_RESULTS.md)
  are the same as for the earlier panel.
* All issued curves were finite. No delivered curve triggered the recorded
  sign or grid warnings. In 192 requests at least one target domain could
  not be assessed. Signs checked at samples give no guarantee between them.
  Algebraic outputs are evaluated from the model and can differ from their
  recorded initial observations. Differential states use measured starts.

### Multiple presentations

An [exact comparison](../scripts/forecast_all/presentations.py) groups
numerical training packets by event identifiers, time grids and complete
columns within each role. It permits a single permutation per role for all
events. The 28 packets give 12 pairs and four singletons. Averaging losses
over presentations of each numerical event first gives 216 entries with mean
0.09896, versus 0.16918 for the reference. This analysis uses measurements
after scoring. It never supplies a renaming or model to construction.
These 216 entries need not be statistically independent.

An independent audit found that reference curves in all four unsupported
packets matched their numerical counterparts sample for sample. In the two
reactor tiers the named graphs beat the obfuscated references on 31 of
32 events. Mean loss changed from 0.07352 to 0.00563. Names, units, role
descriptions and access to a graph differ simultaneously. The two hard-device
prompts both lacked a supported interpretation. Their 32 scores represent
16 distinct numerical events and average 0.84680. They account for 63.39%
of total summed event loss under the original weighting. There is no
corresponding fitted graph to establish what a better interpretation would buy.

### Prioritizing inspection

The squared disagreement $D$ between graph and reference predictions,
scaled exactly like NMSE, was ranked before scoring. At least one forecast
must have error at least $D/4$ by the squared-error midpoint identity.
Of 11 comparisons where the bound exceeded 0.10, the graph itself exceeded
0.10 only three times. The bound gives a reason to inspect both.

The highest tenth of the 344 comparable requests captured 38.94% of graph
loss, versus 10% in expectation for uniform inspection. Ties at the cutoff
share fractional weight. Spending a tenth within each variant captured
38.71%. The pooled ranking found only 12.11% of loss across all 408 requests,
because it cannot rank the 64 reference-only events. One T2-hard event
accounted for 50.94% of the graph loss it found. The midpoint forecast
averaged 0.04622 on the comparable set, worse than using the graph alone
at 0.03866.

## Which extra work helped?

To isolate the change in forecast source, replay a fixed set of stored
alternatives on the same 408 events. Add one option at a time, using
preselected models and the observed simulation status. A fit with an
unresolved scientific conclusion can still supply a diagnostic curve.
This is an ablation of forecast choice. The [paper plan](PHASE_C_PAPER_ABLATIONS.md)
also calls for equal-budget comparisons of the searches themselves.

| Options added in order | Changed requests | Better / worse | Old → new mean on changed requests | Mean on all 408 |
|---|---:|---:|---:|---:|
| Measured start held constant | — | — | — | 1.71497 |
| Filtered linear reference | 408 | 336 / 72 | 1.71497 → 0.15039 | 0.15039 |
| Registered graph | 208 | 158 / 50 | 0.09312 → 0.03128 | 0.11886 |
| Revision preserving the other outputs | 16 | 10 / 6 | 0.06891 → 0.06529 | 0.11872 |
| Reuse of saved fits | 52 | 32 / 20 | 0.08155 → 0.09467 | 0.12039 |
| Finer simulation of an optimizer checkpoint | 8 | 1 / 7 | 0.00788 → 0.01483 | 0.12053 |
| Additional graph fitting | 76 | 58 / 18 | 0.10835 → 0.02377 | **0.10477** |

The 76 additional cases comprise 64 requests with missing intervention
evidence and 12 where a symbol check omitted public fixed covariates.
All 12 of the latter became forecastable by graphs after adding only
declared static quantities to the name check. Their mean NMSE fell from
0.39436 to 0.000074. Neither reusing a saved fit nor refining the grid of
a checkpoint improved the overall mean here. Keep the associated warnings.

A separate joint revision, allowed to change other outputs, failed the
insulin sign check on canonical named T2-hard `train_005`. It also failed in
the archived experiment. On the 207 successful comparisons the joint
revision averaged 0.02878 versus the original 0.02976. Counting its failure
as a missing forecast with no explanation would bias this comparison. The
chosen protected forecast for that request succeeded and scored 0.33355.

### Cost

Replaying all numerical alternatives and their checks on the Mac mini took
33.40 s across 408 events once the models were loaded. The 112 model loads
and integrity checks took another 46.87 s. This measures one local run.
Recovering extra fits is a separate cost. The numerical stage starting
from the 140 existing fit decisions took 8 min 35 s with five workers,
including reference fitting and 69,971 additional optimizer evaluations
on omitted-event experiments and 93 on the full-training runs. Initial
graph construction and fitting are excluded from both timings.

## What was established about a specification?

The audit preserved all 140 scientific reports. None of the 28 legacy
variants supplied the assumptions required by the probabilistic assessment.
The corresponding field stayed unassessed. The legacy graph checks and
training diagnostics still ran wherever supported. A curve, a small NMSE
and a mathematically certified claim about a mechanism are different results.

The synthetic controls illustrate why. Two systems obey either
$\dot y=u$ or $\dot y=v$, with the same initial state. When the fitting
events always have $u=v$, both explanations imply identical observations.
On a new event with opposite inputs the two possible final values are 2.5
and 1.5. The pipeline gave a numerical forecast ending near 1.501 and
retained the unresolved assessment. For any common prediction, the larger of the two
mean squared errors is at least 0.05813789367675781 on this grid.

When the inputs varied independently, a false prohibition on the first
input was flagged for review. With the same data and that single prohibition
removed in a separate control, forecast MSE against the noiseless means on
four new input schedules fell from 0.014535 to about 1.71e−8. When the second
input was the true driver the error was about 7.03e−10 under either prompt.
This is a controlled example with one training noise draw. Real prompts
were never edited.

## Separate synthetic transfer check

Orion replayed the [twelve previously scored synthetic systems](PHASE_C_ORION_FINAL_TRANSFER.md).
The procedure kept all 40 original curves exactly and supplied eight
reference curves where the scientific procedure had abstained. All 48
passed the recorded numerical and sampled sign checks. All twelve original
scientific exports were preserved, including two warnings and two abstentions.
This is a retrospective check on previously studied systems.

| Group | Events | NMSE including the start | NMSE after the start |
|---|---:|---:|---:|
| Original forecasts | 40 | 0.03446 | 0.03532 |
| Additional reference predictions | 8 | 0.65509 | 0.67147 |
| **All requests** | **48** | **0.13790** | **0.14135** |

Nine of twelve systems met the mean 0.10 criterion under either convention.
Three of the four new `briar` events scored below 0.05. Its fourth scored
0.732 after initialization. All four new `glade` events exceeded 0.10.
The eight newly covered events account for 79.18% of summed event loss.
The old transfer protocol included the start. The main study above excludes
it. The 41-sample transfer events have zero initial error, giving the exact
factor 41/40 between the columns.

In this synthetic study the public prose left input interpolation unspecified.
The numerical reference assumed linear interpolation. The evaluator used
inputs held at their left value. All 28 familiar public prompts do specify
linear interpolation.

In a separate sensitivity analysis, Orion selected between linear and
left-held interpolation for the reference model by normalized error under
internal training-event omission. All 12 synthetic systems chose left-held
inputs. The eight additional forecasts all improved, with mean post-initial
NMSE moving from 0.67147 to 0.65779. With the original 40 graphs fixed the
overall mean moved from 0.14135 to 0.13907. Both newly covered systems
still exceeded 0.10. These comparisons leave the primary results unchanged.
Some unused numerical alternatives violated prescribed signs. None of the
issued curves violated the sampled signs.

## Reproduction

From Bash, use the [release environment](PHASE_C_GRAPH_RELEASE.md) with the project
checkout on the import path. The constructor takes the public prompt and
training observations only. Use new output directories for a different
algorithm or dataset. Repeating a command on matching artifacts checks the
saved identity and resumes. Neither training receipts nor data are tracked.

~~~bash
set -e
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
u=artifacts/phase-c-development-final-v2/public
o=output/forecast-study-reproduction
module=scripts.forecast_all
python -m "$module.prepare" --root "$o/base" --workers 4 "$u"/*/
python -m "$module.fit" --base "$o/base" --root "$o/numerical" --workers 4 "$u"/*/
base=(--base "$o/base" --numerical "$o/numerical")
panel=("${base[@]}" --root "$o/forecasts")
python -m "$module.batch" "${panel[@]}" --workers 4 "$u"/*/
python -m "$module.sensitivity" "${panel[@]}" --out "$o/inputs" "$u"/*/
python -m "$module.inspection" "${panel[@]}" --out "$o/inspection" "$u"/*/
python -m "$module.score" "${panel[@]}" --out "$o/scored" "$u"/*/
python -m "$module.inspection" "${panel[@]}" --out "$o/inspection" --results "$o/scored" "$u"/*/
python -m "$module.effort" "${panel[@]}" --out "$o/time" "$u"/*/
python -m "$module.audit" --forecasts "$o/forecasts" --results "$o/scored" --out "$o/audit" "$u"/*/
python -m "$module.controls" --root "$o/controls"
python -m "$module.clause_control" --root "$o/clause"
python -m "$module.report" "${panel[@]}" --results "$o/scored" --audit "$o/audit" \
  --probes "$o/inputs" --inspection "$o/inspection" --effort "$o/time" \
  --controls "$o/controls" --clause "$o/clause" --out "$o/review" "$u"/*/
python -m "$module.figure" --results "$o/scored" --out "$o/figure"
python -m "$module.presentations" "${panel[@]}" --results "$o/scored" --out "$o/presentations" "$u"/*/

# Supplementary omissions, discovered across all training packets
python -m "$module.paired_inputs" "${base[@]}" --out "$o/paired" --workers 4 "$u"/*/
python -m "$module.paired_score" "${base[@]}" --root "$o/paired" --out "$o/paired-score" "$u"/*/
# Display only, after scoring
python -m "$module.paired_figure" --panel "$o/paired" --scores "$o/paired-score" \
  --out "$o/paired-review" --public "$u/phase_c_dalla_man_t2_canonical_named_hard_rates_v1" \
  --driver insulin_pmol_per_kg_min --control train_003 --label 'I=Insulin (pmol/L)' \
  --label 'Gp=Plasma glucose (mg/kg)' --axis Minutes \
  --caption 'T2-hard   /   Insulin infusion and the matched control'
~~~

The optional archive comparisons for the audit use `--prior` pointing to
the earlier graph panel and `--study` pointing to the earlier response study.
All 140 parent digests matched and all 208 earlier registered arrays were
reproduced. An independent arithmetic check of all 1,195 finite attempts
matched to within 3.6 × 10⁻¹⁵ in event NMSE. The independent check of the
48 synthetic forecasts matched within 4.5 × 10⁻¹⁶.

| Record | Identifier |
|---|---|
| Numerical forecast code | `e0f2270f5809997c5c511ac655f9f4c7682fae72` (Git commit) |
| Main predictions | `00c66878e95473cee588df0032a6c2280166513dd554b3aac3ce1e31fe247d99` |
| Inspection order | `ba343a60124af51159d9645ab3f731c041971d27e5c086cb370428ec176a15a2` |
| Supplemental paired predictions | `d25c0974678ac1a34be680d577882cf5ffaef54cf7d94c2d88c75a48b3311574` |
| Synthetic transfer predictions | `3f54be12f3f0a6b1d7c0ef1ce37f6b2bc3bf699d358cadd0baab1961e83fb9e5` |

The prediction code predates the separate audit correction and supplementary
experiments. Use a version containing this document for all commands. Digest
checks verify file identity. The recorded order of operations supplies the
chronology.
