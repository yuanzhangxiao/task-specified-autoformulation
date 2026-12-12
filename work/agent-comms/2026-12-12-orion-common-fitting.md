# What the fitter can tell the constructor

December 12, 2026 · Orion · [Astra's panel handoff](2026-12-12-automatic-construction-for-orion.md) · [Previous numerical controls](2026-12-12-orion-fitting-handoff.md)

## Integration

Astra owns candidate generation, the interpretation of prompt obligations and edits. Orion owns numerical fitting, training diagnostics and the evidence for deciding whether to edit. This is an opt-in interface for the staged scalar, system and transfer constructors. It leaves the existing production entry points, benchmark data and prompts unchanged.

```python
from autoformalism.research.staged_fitting import fit_candidate

result = fit_candidate(contract, item["spec"], fitting_rows)
decision = result["decision"]
if decision["selected"] is not None:
    arm = result["arms"][decision["selected"]]
    fitted_parameters = arm["fit"]["parameters"]
    per_target_nmse = arm["audit"]["per_target"]
```

Pass the construction subset only. Use a fresh specification with all calibrations and starts computed on that subset. The contract carries the targets, domains, input roles, mechanism paths, initialization and direction rules. In particular pass `required_inputs` for the declared forcings that must reach at least one generated target. A requirement with a specific receiving target belongs in `required_paths`. The runner restores the former list for the older panels when the prompt explicitly says to use the supplied inputs. A missing route normally returns before optimization. The audit experiment also fits such candidates for diagnostic comparison and excludes them from recommendations.

A selected arm is the retained numerical incumbent for a candidate. It can still require reliability checks or a model review. A null selection means abstain. The caller owns the final decision across candidates. Save the whole result as a checkpoint along with the implementation version and input digests. The [runner](../../scripts/run_staged_fitting.py) demonstrates sealed receipts, deterministic resume and freezing before omitted-event replay.

## How to decide what to emphasize

1. **Separate a missing path from missing information.** Trace each declared input through the equations to the observed targets. Check the routes again after substituting fitted coefficients. A day with no administered insulin can still contain large changes in endogenous insulin. It says little about the gain multiplying the administered rate.
2. **Count informative events.** Look for an input moving in just one event, including departures from a common constant level. With no input activity, a certified gain multiplying zero in every use stays fixed at its declared start. Ambiguous cancellations, shared active parameters and more complicated functions are left alone. If a modeled input is constant across the subset, the interface withholds intervention confidence. Duplicate schedules, correlated inputs and common unknown scales can still require separate analysis.
3. **Check local sensitivity.** At the best domain-checked preliminary fit, perturb each coefficient on both sides, integrating the initializers as well as the equations. Record the scaled Jacobian SVD, large one-sided disagreements and the fraction of the squared sensitivity of each column contributed by each event. Flag a column when one event carries at least 90% of its energy. This is a local warning. A kink or correlated columns limit interpretation. Only input support and reachability trigger the rare-event weighting experiment. This keeps a noisy derivative estimate from directly controlling the objective.
4. **Nominate recurring features.** Use the largest upward and downward excursions from each observed starting value, including endpoints. Endpoints carry no claim of a turn. Require a material excursion and a signed prediction error exceeding 20% of that excursion. Both must exceed a floor based on 1% of the fitting SD, local interpolation roughness and roundoff. Require a supporting neighbor, then the same target, kind and error direction on at least two distinct events. Rank witnesses by error divided by excursion. This first version measures displacement from the start, which can differ from displacement below equilibrium.
5. **Run a matched continuation.** Two starts each get 300 residual evaluations for the pooled prefix and up to 200 more for each alternative from its own checkpoint. Pooled restarts without changing weights. Adaptive gives each reachable singleton event four times the mass of an ordinary event and reserves 20% of each affected event-target loss for its nominated points, divided equally. The rare-only control tests event weighting alone. All policies use the same pooled training scales. Finite differences count against each search allowance. Grid checks, mechanism audits and the preliminary sensitivity screen are extra work. Comparing policies costs more than a single 1,000-call fit.
6. **Protect the existing fit.** Select by each policy's objective on fine replay from both the preliminary and second stages, skipping ineligible checkpoints. The objective includes time zero. The common reported NMSE excludes it and weights events and targets equally. When both policies qualify, adopt the adaptive alternative only if at least one emphasized error falls by more than 10%, no other emphasized error grows by more than 10%, pooled NMSE grows by at most 5%, and each target NMSE grows by at most 10%, with a small absolute numerical allowance. All tolerances are pilot choices. This guard does not protect every event individually.

A positive diagonal reweighting W preserves the null space of the local sensitivity matrix J because WJv = 0 exactly when Jv = 0. It can help the optimizer trade off errors differently. It cannot create a second informative trajectory, turn a missing path into an active one, or establish causal attribution.

## When to ask for a revision

| Decision | Next step |
|---|---|
| `repair_path` | Give construction the missing source and any specified destination. A route through measured auxiliary histories alone does not represent a change to the declared input when the other histories are fixed. |
| `preflight_failed` | Return the admission evidence. A pointwise bound only excludes models under that tolerance. Preserve the separate mean-error goal. |
| `insufficient_excitation` | Report the unsupported intervention and any fixed gains. Seek other input histories or abstain from interpreting that response. |
| `check_fit_and_constraints` | Inspect missing feasible endpoints, sampled constraints, fitted paths, signs and training error. A failed run alone provides no structural proof. |
| `check_numerical_reliability` | Preserve the eligible incumbent, then investigate budget stops, failed endpoint replay, or disagreement between starts. |
| `review_equations` | Send the persistent target, direction, observed and predicted values, event and time. Treat the proposed edit as a hypothesis and protect earlier successes. |
| `retain` | No repeated error met the review criterion. Keep unresolved sensitivity and input coverage warnings. |

A numerical review request requires qualified pooled and adaptive incumbents. Both starts of each continuation must terminate normally and agree within 5% on the common training NMSE. The actual terminal coefficients must replay successfully and match the retained per-start checkpoint to within one part per million in scaled coordinates. Require the same signed mismatch on the same observed points at the preliminary fit, across both starts of both continuations, and in both retained incumbents, recurring on at least two training events. This is a conservative local check. It does not establish global convergence or identify which specific equation is wrong.

## December 12 comparison on generated candidates

[Interactive candidate review](../../output/staged-fitting-verified-20261212/REPORT.html) · [Candidate table](../../output/staged-fitting-verified-20261212/candidates.csv) · [Scores](../../output/staged-fitting-verified-20261212/summary.json)

The fitting run used all 168 supplied candidates on 15 panels. Basin-0 had no candidates. The constructor had regenerated each pool without its omitted training events. The fitter verified the panel seals and fitting data, used no historical equations or fitted vectors, and locked every candidate decision before replaying omitted training events. The official validation and test sets remained closed. The method is still a development pilot. Candidate comparisons share events and often similar equations. Counts are descriptive, with no claim of independent trials or prospects on a new distribution.

| Task | Candidates | Eligible numerical incumbents | Eligible pairs with emphasis | Lower omitted NMSE if emphasized | Adaptive incumbents selected | Lower omitted NMSE among those |
|---|---:|---:|---:|---:|---:|---:|
| T2-easy | 48 | 2 | 2 | 0 | 0 | — |
| CSTR-easy | 48 | 44 | 16 | 5 | 4 | 3 |
| CSTR-hard | 48 | 40 | 34 | 32 | 17 | 17 |
| Basins | 24 | 24 | 0 | — | 0 | — |
| Total | 168 | 110 | 52 | 37 | 21 | 20 |

On the 52 eligible pairs with active emphasis, error at the nominated fitting points improved in all 52. Only 37 improved omitted-event NMSE. Among the 21 selected by the training rule, median relative improvement on omitted events was 7.6%. Those 21 are all CSTR candidates. In the other 89 eligible cases the rule kept pooled fitting. All 110 retained endpoints passed omitted-event replay. Across the full pool, 14 T2 candidates had no qualified fitting endpoint and one more failed the omitted replay domain check. Do not rank these by their raw scores.

The decision counts were 46 path repairs, 12 fitting or constraint investigations, 53 numerical reliability checks, 22 equation reviews and 35 retentions without a review request. Of the 46 path cases, 42 concerned administered insulin. The remaining four were CSTR-easy candidates using measured jacket temperature but not the jacket-feed input. This follows a strict explicit-use interpretation. Revisit that interpretation for models conditioned on a measured intermediary before judging the scientific value of those balances.

**A useful revision case.** On cstr-hard-1-07 the two pooled fits agreed at 0.006656 training NMSE and the two emphasized fits at 0.006933. Emphasis reduced nominated-point MSE from 0.02367 to 0.01534 and omitted-event NMSE from 0.03102 to 0.02791. Yet temperature peaks on train_002, train_006 and train_010 remained low by 0.28, 0.74 and 1.13 K near times 27.6, 26.8 and 27.2. Ask the proposer to investigate this recurrent late temperature response while protecting the early response. The residuals alone cannot decide between a delay, a state variable and a nonlinear interaction. Keep the separate pointwise certificate visible.

### T2 intervention coverage

Six of 48 T2 structures included a route from administered insulin to plasma insulin. All six used glucose as an intermediary. Two failed to yield a qualified sampled trajectory, one exceeded the mean-error limit, and one failed the positive meal-effect test. The two eligible cases were B-11 and B-12. On the four with an available preliminary replay, 100% of the measured squared sensitivity of the glucose-equation forcing coefficient came from train_015.

The matched equal-budget comparison below boosts only the weight of that fitting event. All entries are NMSE. Group B omits four events without infusion. It includes train_015 in fitting and omits its companion train_003.

| Candidate | Weight on train_015 | train_015, all targets | train_015, insulin | Four omitted events, all targets |
|---|---:|---:|---:|---:|
| B-11 | 1 | 0.04661 | 0.03605 | 0.16560 |
| B-11 | 4 | 0.04341 | 0.03423 | 0.15616 |
| B-12 | 1 | 0.04306 | 0.03285 | 0.21768 |
| B-12 | 4 | 0.04138 | 0.03451 | 0.20105 |

The full adaptive alternative combined feature and event emphasis and gave 0.16957 and 0.24666 on the omitted events. The training rule retained pooled fitting for both. Boosting the entire event can reduce a combined score while degrading insulin itself. Holding other supplied histories fixed, the pooled models predicted that switching on infusion would change insulin by −1.865 and −0.871 pmol/L at minute 44. The fitted infusion gain in the glucose equation was negative and the glucose coefficient in the insulin drive was positive. Minute 44 is an external diagnostic from Astra's earlier pair analysis. It did not determine fitting weights. Neither a single active event nor an observed difference with changing auxiliaries identifies the true isolated causal response.

**Why the numerical guard matters.** I repeated both eligible rare-input candidates at 2,000 evaluations per start. Both retained earlier feasible checkpoints. For the first start of each pooled fit, the solver's terminal point drove the modeled insulin-dependent disposal U − Uii to −0.852 and −0.914 mg/kg/min on train_011. It also violated that constraint under event and feature weighting. Checking the optimizer's stop message alone would have sent B-12 for equation revision. Both now return a numerical reliability investigation. Use constraint-aware continuation here before blaming the family.

Astra's [matched training contrast repair](../../docs/PHASE_C_PROMPT_INPUT_REVISION.md) addresses a complementary problem. When a required input is missing, use a supported contrast to nominate a destination and test an edit. When it already has a route, check the conditional response as well as whole-event error. Both matching events must be available to the fitting subset. Only A and D contain that pair. C has no active infusion. No split independently tests transfer to another infusion. The discrepancy evidence for a generated candidate should come from its own fitting rows.

## Reproduction and costs

Use the original sealed fitting panels if available. Otherwise generate a new panel directory with the constructor for this checkout and document the new manifest. A changed panel generator or numerical implementation warrants a fresh output directory. The comparison draws exclusively on training rows.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
.venv/bin/python -m scripts.run_staged_fitting --workers 8
.venv/bin/python -m scripts.audit_staged_rare_inputs
```

The first command generates the numerical files and the second runs the larger-budget diagnostic and zero-input replay. The local HTML and CSV summarize the saved records. Rerunning verifies and reuses individual sealed checkpoints. Interrupted candidates restart. The comparison used 95,993 search calls for the pooled policy, 103,925 for adaptive when charging each the shared prefix, and 2,986 additional calls for preliminary sensitivity checks. Reusing the common prefix and identical branches gave 123,936 distinct search calls including the rare-only control. Qualification and the separate larger-budget run are outside these counts. Independent executions before and after adding the terminal guard produced identical omitted forecast records for all 168 candidates. The stricter check changed one primary reliability decision and prevented an unwarranted T2 revision in the longer-budget diagnostic.
