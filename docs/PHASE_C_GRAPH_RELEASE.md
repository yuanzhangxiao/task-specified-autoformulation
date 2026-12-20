# Automatic graph discovery and specification assessment

**Research freeze 3 · 19 December 2026** · [Executable interface](../scripts/graph_release/research.py) · [Algorithm tables](PHASE_C_GRAPH_ALGORITHMS.tex) · [Independent forecast report](PHASE_C_ORION_FINAL_TRANSFER.md)

**Subsequent forecast experiment.** The [all-event study](PHASE_C_ALL_FORECASTS_RESULTS.md) preserves the evidence and abstentions of this release. It provides separately labelled numerical predictions for all 408 requests, including the 200 that this release declined.

**Decision.** Keep the estimator fixed as a reproducible research baseline for new forced dynamical systems with a declared interface. The code goes from a public specification and training events to fitted equations, competing hypotheses with warnings, or an explicit abstention. It can forecast a new event from its measured starts and supplied signals. No scientific model, human transcription, trial-specific equation menu, simulator, model API or accelerator is required to run the portable procedure. There is no claim that it understands arbitrary prose or has solved every Phase C task. We have left the official validation and test splits closed.

| Component | Pinned source | Identity printed by the command below |
|---|---|---|
| Forecast and scientific decision | `4e994af9b1524c79e65961d245c3892df67c73bb` | `46720e359ec08c4d859cbf3c4ee45fd38660c09ae124e24494b9f5a732d1cad5` |
| Report interface with sensitivity warnings | `b85c10ef7d7840f50f5cec05cb89aa11f9420a50` | `f8e1cee0c3354b3a0587e3f83f9665fda59bffd824842e2847dda589773ca6bb` |

Use a checkout containing both versions. The second layer reveals equations, assumptions and limitations of reported probabilities. It can withhold an unsupported number and flag a new initial value. It cannot alter equations or forecasts. Subsequent comparison and audit modules do not enter either identity. Each fit also records its source-tree hash and numerical environment. Preserve the original receipts when comparing versions. A successful resume authenticates previous work. A fresh directory is needed to measure a repeat run.

## Try both outcomes on a new machine

Run from the repository root. Project infrastructure uses Unix file locks. Install the project with its `dev` and `casadi` extras into a Python 3.12 environment. The measured reference environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3, Pydantic 2.12.5 and CasADi 3.7.2. The source checkout is needed because experimental runners live under `scripts`.

~~~bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
api=scripts.graph_release.research
python -m "$api" identity
d=output/my-first-graph
python -m scripts.graph_release.example --root "$d"
python -m "$api" fit --public "$d/public" --root "$d/run"
python -m "$api" predict --root "$d/run" --events "$d/events.json" \
  --out "$d/forecast.json"
python -m "$api" fit --public "$d/forbidden" --root "$d/refusal"
~~~

The [fixture](../scripts/graph_release/example.py) makes varying pulses, six measured events, a new schedule and two specifications. No reference equation is in the packet. The first run recovers $\dot z=0.5\,u$, $z(0)=0$, $y=2+z$ and ends the new event at 2.21875. This is a simple wiring example. A direct integrator for $y$ would predict the same observations. The hidden realization is required by the prompt. The second prompt bans the only varying driver. At time 0.5, `train_004` and `train_005` read 2.125 and 2.095703125. The best common prediction misses at least one reading by 0.0146484375, well above the declared bound $10^{-7}$. The output asks for clarification and shows the evidence. The program never silently removes the ban.

We repeated all three commands in a clean export of tracked Python sources at `c44c79fa` with the same installed environment. The successful report, refusal and prediction matched byte for byte.

### Supply your own problem

1. Use a real directory containing `proposer_prompt.txt` and `train.json`. The latter has exactly `{"name":"train","rows":[...]}`. Each event needs a unique `train_...` identifier in `trajectory_id`, an increasing numeric `time` vector, dictionaries `inputs` and `auxiliaries` of time-aligned series, `covariates` of known scalar values and `targets` of observed series. Use empty dictionaries where appropriate. Inspect the generated example for exact JSON. Supply the same channel sets throughout. Finite samples and all measured starts are required. Only include auxiliaries actually available at prediction time.
2. Start the portable specification with a sentence like `Predict y and z.` Then say `Use measured initial values.` Optional complete sentences include `y must remain nonnegative.`, `a or b must affect y.`, `y must affect z through a hidden state.` and `c cannot affect z.` Separate them with periods and whitespace or newlines. Upper and lower case in identifiers matter. An output used as an upstream driver must be declared in an acyclic target order. A signal in a disjunction does not individually become mandatory.
3. Omit an error contract for descriptive assessment. To specify a pointwise upper error bound give one sentence per target like `Error bound for y = 0.01.` For independent Gaussian errors with known post-start SD give one per target like `Gaussian SD for y = 0.02.` Do not mix declarations. Exact inputs and initial readings are assumed. The optional `--rule paired` uses supplied scales for normalization and a prespecified sign-symmetry assessment of disjoint whole-event contrasts. It requires the same SD fields and does not provide a Gaussian posterior. The fitting procedure still uses the scales for its numerical screening. If neither assumption is defensible, use descriptive mode. Never choose between tests after seeing which rejects.
4. The [grammar](../scripts/graph_release/language.py) allows at most six targets and twelve other channels, identifiers with a leading letter and up to 47 further letters, digits or underscores, and a prompt of at most 16,384 characters. Avoid reserved `t`, `or`, `and` and the `af_` prefix. An unknown compulsory sentence, unsupported dependency or malformed input can produce an abstention or an input error. Errors are distinct from findings about the science.
5. Inspect `run/report.json` before prediction. Look at `route`, `action`, `reason`, `models`, `scientific_review`, `guard_reasons` and `coverage`. The detailed evidence is in `run/fit/export.json` and `run/science/summary.json`. Preserve the whole run directory. The displayed equations are rounded for reading. Use the sealed numerical export for forecasting. Alternative 0 is primary. Use `--alternative 1` only when that entry exists.
6. Supply `events.json` as a list of objects with exactly `time`, `initial`, `inputs`, `auxiliaries` and `covariates`. The initial dictionary maps each target to its measured start. No future targets are accepted. The response includes design warnings, for example an initial condition outside the span of training values. Warnings require judgment. There is no model to deploy after abstention.

## Exactly what is automated?

**General route.** A [single contract dispatch](../scripts/graph_release/release.py) selects the portable reader for a specification starting with Predict or Forecast. It checks every sentence against roles in the training file. Developers supplied the grammar, mathematical primitives, prices, budgets, tolerances and optimizers. Channel names do not select an equation family. Public obligations, admissible differences in recorded interventions, and fitted terms determine the graph, hidden states, gains and response rates. The program verifies that required paths survive realization. A training-specific graph and parameter vector are its *outputs*. It can return several competitive realizations. Scientific interpretation of an unmeasured state is a separate claim.

**Existing prose route.** The established Phase C packets have richer mechanisms and a separate controlled reader. Their [constructor](PHASE_C_GRAPH_PROTOCOL.md), [protected recovery](PHASE_C_ORION_PROTECTED_FIT.md) and [sign handling](PHASE_C_ORION_SIGNED.md) retain earlier domain conventions, including balance and pathway handling. The same public entry point serves both routes. They do **not** search an identical equation class. Supporting the previous packets is useful but supplies no independent evidence of language transfer. Unsupported text is never sent to a weaker parser after refusal. The release makes no LLM calls. It also contains no new general natural-language interpreter.

### Decision sequence

| Step | Rule | Scope |
|---|---|---|
| Construct | Compile graph alternatives and prohibitions, generate candidate terms from signal roles, share paid states and search lower-cost graphs first | [Algorithm and search proof](PHASE_C_GRAPH_SEARCH.md) |
| Eliminate | Use impossible contrasts, monotone reachability and fixed-column bounds. Record the reason and outstanding work | [Finite-library theorem](PHASE_C_GRAPH_MINIMAX.md) |
| Fit and revise | Fit the simplest admitted equations. On eligible numerical failure, widen to continuous-rate models, propose additions, replacements and deletions from integrated residuals, then refit joint trajectories | [Revision implementation](../scripts/graph_release/flow_revision.py) |
| Challenge a specification | Use an exact bound, or a predictive bank fitted on separate training events and simultaneous tests under a declared law. A dispute yields evidence and a review request | [Derivation and guarantees](PHASE_C_GRAPH_CONDITIONAL.md) |
| Decide | Withhold an unread, conflicted or unverifiable fit. Recheck all exported alternatives, including signs and numerical path probes, before forecasting | [Guard](PHASE_C_GRAPH_GUARD.md) |
| Report | Distinguish a bank-conditional model probability, a simultaneous scientific challenge, missing information and a numerical refusal | [Risk and identification](PHASE_C_GRAPH_DESIGN_RISK.md) |

A missed numerical target warrants investigating the search budget or model family. A verified violation of a qualitative ban warrants review of that ban, measurement assumptions and initialization. Failure to reject a ban leaves it open. Jointly moving inputs can warrant an OR without identifying the individual source. Protective requirements are not overwritten. Forecast fit and scientific assessment answer separate questions, even when both concern the same mechanism.

## Performance ledger

The following experiments have distinct denominators. Report them separately. The threshold of 0.10 for mean normalized squared error (NMSE) is a registered development yardstick. It carries no statistical significance.

| Study | Evidence | Limitation |
|---|---|---|
| [Independent portable transfer](PHASE_C_ORION_FINAL_TRANSFER.md) | 9/12 systems passed. 40/48 events issued. 10 complete systems averaged 0.03446. Two abstentions and one miss | Purposive forced ODEs, exact starts, noise-free observations. Decision sealed before prediction schedules |
| [Fit allocation](PHASE_C_ORION_MATCHED_ALLOCATION.md) | Four methods passed the same 14/16 new systems. Residual revision versus broader search improved 1, tied 11, worsened 2 among 14 common completions | Isolated continuous constructor. An alternative ranking improved the shared mean but its extra covered system scored 0.21665 |
| [Existing suite](PHASE_C_GRAPH_PROTOCOL.md) | 17/28 full-training fits issued, 12/28 had complete omitted-event coverage, 10/28 passed. 208/408 forecasts, 72 with warnings. Mean NMSE 0.03128 on issued events only | Familiar and related variants. Four training-only omissions per variant. No score imputed to the 200 abstentions |
| [Prohibition challenges](PHASE_C_ORION_SPECIFICATION_TRANSFER.md) | 6/14 incorrect bans challenged, 0/10 correct bans challenged | Mixed prespecified procedures, limited information and small counts |
| [Reporting](PHASE_C_ORION_REPORT_TRANSFER.md) | Midpoint Brier 0.31286 to 0.21911. Named point coverage 24/32 to 6/32. The six common probabilities stayed identical | 12 pairs of observationally indistinguishable systems. The gain comes from withdrawing unsupported precision |
| [Unit conversions](PHASE_C_ORION_UNIT_CONVERSION_AUDIT.md) | 10/10 linked or rounding-level cases withheld, 10/10 clearly varying cases preserved. All 480 replays unchanged | An affine offset still changed one issued probability from 0.861 to 0.631 |
| [Finite graph search](PHASE_C_GRAPH_SEARCH.md) | 72/72 ordered results matched independent exhaustive enumeration, with 2,247 expanded nodes against 258,048 subsets | Conditional on the finite edit grammar and a fixed concrete predicate |
| [Projection experiment](PHASE_C_GRAPH_MINIMAX.md) | On 120 new fixed-dictionary designs, 10,020 to 90 attempts, 105 to 120 completed certificates | Later research extension. Whole-library proof and weak-signal shortcut are outside the lock |

**A necessary distinction.** On CSTR-hard a single pair already forces the need for a feed concentration path under the stated assumptions. On T2-easy the automated fit reproduced the administered-insulin contrast at 44 minutes (15.840 versus 15.992 pmol/L). The largest meal-related glucose contrast came almost entirely from other supplied histories. [Fitted equations, limits of the comparisons and a lower bound for unseen starts](PHASE_C_GRAPH_RESPONSE.md).

### Statistical claims we can defend

* The fitted predictive mixture gives a conditional probability of the *joint statement*. A full Bayesian hierarchy could integrate unknown parameters and a prior on text reliability. The release uses fitted points and explicit costs. See the [general family model](PHASE_C_GRAPH_EVIDENCE.md) and the [implemented conditional model](PHASE_C_GRAPH_CONDITIONAL.md).
* Under the stated observation and initialization assumptions, the probability of any false necessary disjunction within one assessment is at most 0.025. The argument covers adaptive graph queries inside a fixed family. This is a chosen error budget. The conditional mixture helps detect real differences. Correctly specifying the null governs error control.
* [Controlled comparisons](PHASE_C_GRAPH_CONDITIONAL.md) demonstrate the power gain from removing shared levels and the failure of independent Gaussian calibration under serial correlation. A prespecified paired alternative remains available under joint sign symmetry. The paired alternative has limited power with few usable events. No calibration is asserted for real-world measurement errors.
* A [separate rank method](PHASE_C_GRAPH_RANK.md) bounds local mixture power retained at a finite simulation budget, and [risk bounds](PHASE_C_GRAPH_DESIGN_RISK.md) identify limitations of passive data and biased model banks. Neither has displaced the registered scientific decision rule. The proposed experiment design policy performed worse than random in its external scenario check.

## Recommended decision before official evaluation

Keep these exact forecast and reporting versions for reproduction. Register the official endpoint, coverage treatment, permitted forecast inputs and scientific success requirements before opening official outcomes. First address the four unsupported public variants, sparse intervention coverage and the distinction between a formally present route and a useful intervention response. Evaluate any changes on new development systems before tagging a successor. Treat experimental projection, rank calibration and model-based experiment selection as separate ablations. Their proofs and controls do not retroactively improve an issued forecast.
