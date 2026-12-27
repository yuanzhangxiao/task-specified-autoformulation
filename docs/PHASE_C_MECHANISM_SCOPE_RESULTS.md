# Which mechanisms does the text require?

27 December 2026 · [Plan](PHASE_C_MECHANISM_SCOPE_PLAN.md) · [Method](PHASE_C_MECHANISM_SCOPE_METHOD.md) · [Construction of counterexamples](PHASE_C_MECHANISM_SCOPE_LOGIC.md) · [Reproduction](PHASE_C_MECHANISM_SCOPE_REPLAY.md)

**Keep optional scientific hypotheses available for model construction. The new automatic readers are too unreliable to replace the earlier scientific checker.** Both retained all nine earlier full-search selections, with mean validation NMSE 0.006691. Orion judged all nine to represent the requested mechanisms. The earlier checker endorsed four, the two-question reader two, and the exploratory direct reader three. These are different evaluations of the same equations.

The important distinction is between an effect a user requires and one mathematical way of producing that effect. In the original full-search selections, all five withheld endorsements involved only extra assumptions according to the independent text review. Simply dropping those tests would also remove all the objections to one separately reviewed model that *reinforced* a percept when the user requested self-weakening.

## What was rerun?

We repeated revision, numerical fitting, selection, and validation on the nine hard, named, clean development systems in the v2.2 expansion. We started with [the same retained graphs and public nominations](PHASE_C_PROCESS_EVIDENCE_RESULTS.md). The experiment isolates the role of interpretation in the revision stage. Initial parent generation was held fixed. There were no task-specific exceptions, manual vote corrections, or selections of a different reader for individual systems.

- Each system used all 16 training trajectories. We regenerated 124 additional revision attempts and their 124 matched numerical refits. All 248 matched the earlier sealed fitting ledger. A separate verification run repeated the optimizations. A fit shared across policies is counted once in each policy using it.
- Each policy received 124 additional fitting slots across the panel, weighted by the original availability of proposed edits. Three systems had no new edit in this round. Matching slots and starting designs allows the optimizer to stop at different evaluations. Total objective calls differed.
- For each reader we replayed selection and open-loop predictions in reverse order, then independently replayed scores. All 36 validation trajectories were forecast, including those with scientific warnings. No numerical fallback was needed. No official test response was accessed. The previous validation comparison was known, so the new results are development evidence.
- The independent answer key, text review and blinded equation review were sealed. We opened them after the final reader's choices and predictions had been fixed and replayed. None entered a candidate, fit, score used for selection or authorization rule.

A full-search arm can use every proposed edit. A required-only arm replaces each edit lacking a required trigger with a matched refit. A disputed motivation therefore also loses its slot. An edit generated for two reasons survives if either was classified as required. All arms retain the same initial pool. Procedures favor a supported choice within the [fixed training loss tolerance](PHASE_C_MECHANISM_SCOPE_METHOD.md) and otherwise retain a numerical forecast with a separate scientific judgment. A supported alternative outside the tolerance is displayed separately, never chosen by inspecting validation.

| Search and reading | Objective calls | Mean training NMSE | Mean validation NMSE | Endorsed | Represented in independent AI review |
|---|---:|---:|---:|---:|---:|
| Extra refitting, either reader | 7,449 | 0.074481 | 0.066194 | 2/9 | 6/9 |
| Required only, two questions | 5,340 | 0.027004 | 0.022107 | 2/9 | 8/9 |
| Required only, direct | 6,090 | 0.013703 | 0.007865 | 3/9 | 9/9 |
| Full search, earlier | 7,194 | 0.010301 | 0.006691 | 4/9 | 9/9 |
| Full search, two questions | 7,194 | 0.010301 | 0.006691 | 2/9 | 9/9 |
| Full search, direct | 7,194 | 0.010301 | 0.006691 | 3/9 | 9/9 |

The 89.9% error reduction from refitting to full revision reproduces the earlier construction result. Neither new interpretation prompt improved that number. The refitting control had one conflict and two unresolved scientific reviews. The two-question required-only arm had a conflict on respiration. A very small error alone is insufficient evidence of mechanism recovery.

| System | Extra refitting | Required only, two questions | Required only, direct | Full search, all readers |
|---|---:|---:|---:|---:|
| Glycolysis | 0.001823 | 0.001823 | 0.001823 | 0.001823 |
| Iodide reaction | 0.010566 | 0.010566 | 0.010566 | 6.50e−17 |
| Josephson junction | 6.47e−18 | 6.28e−18 | 6.28e−18 | 6.28e−18 |
| Respiration | 0.155888 | 0.155888 | 0.027711 | 0.027711 |
| Trimolecular reaction | 6.03e−18 | 6.03e−18 | 1.77e−15 | 1.77e−15 |
| Pumped laser | 3.46e−16 | 3.46e−16 | 3.46e−16 | 3.46e−16 |
| Binocular rivalry | 0.002334 | 0.002334 | 0.002334 | 0.002334 |
| Incubation | 3.77e−18 | 3.77e−18 | 3.77e−18 | 3.77e−18 |
| Chemotaxis | 0.425138 | 0.028348 | 0.028348 | 0.028348 |

The table reports whole-event development validation NMSE. For each output we averaged squared errors after the observed initial point and divided by the variance of that output over the training observations. We averaged equally over outputs, events and finally systems. Differences near numerical zero have no practical ranking significance. The large change in the average comes from a few specific interventions.

Compared with extra refitting, the full search improved all four validation schedules for iodide, all four for chemotaxis and three of four for respiration. The positive nutrient pulse was the exception. Its error rose from 0.002189 to 0.006405. On the faster sinusoidal nutrient schedule the error fell from 0.484576 to 0.091480. These are paired descriptions of the development events, with no independence assumption across schedules.

## One equation form, two different obligations

A fitted term in two independently selected models has the form

\[
 v(y,z)=k\,\frac{K^2}{K^2+y^2}\,y z,\qquad
 \dot y=f(u,y)-v(y,z),\qquad
 \dot z=g(y,z)-v(y,z).
\]

In **iodide**, the statement requires a hidden stock responding to iodide and removing it. That stock could regulate removal without also being consumed. Joint consumption is an additional hypothesis. The two-question reader left it open. The direct reader was inconsistent. Allowing the edit reduced validation NMSE from 0.010566 to approximately zero. This shows the practical value of the candidate in this search. It does not identify a unique physical law.

In **respiration**, the statement also says that consumption depletes the oxygen stock. Joint consumption is required under the independent reading. The two-question reader could not establish it, while the direct reader required it. Withholding the edit raised the error from 0.027711 to 0.155888. Thus 0.014242 of the two-question mean gap of 0.015416 came from replacing the 20 disputed respiration slots. About 0.001174 came from replacing 44 slots triggered solely by hypotheses the reader considered optional. Essentially all of that smaller difference came from iodide. The direct reader classified the iodide trigger as disputed and replaced just those 20 slots. Its ablation gives no isolated estimate for optional triggers.

[Shared search budget and precise ablation](PHASE_C_MECHANISM_SCOPE_METHOD.md) · [Why an effect does not determine a unique wiring](PHASE_C_MECHANISM_SCOPE_LOGIC.md)

## Where the language readers succeeded and failed

Each method examined the same public statement, supplied aliases, measured roles and a single typed proposition. The primary method asked whether a model could obey the statement with and without the property. The [exploratory follow-up](PHASE_C_MECHANISM_EXPLICIT_PLAN.md) asked for a literal classification with an explicit instruction allowing parallel pathways. Both required citations for binding judgments, checked seed identities, and used the same voting procedure. Specific exclusions inherited from the previous procedure remained protected. Silence, explicit permission, and uncertainty are retained separately. Logical consequences are propagated after voting.

The [common earlier-reader comparison](PHASE_C_MECHANISM_SCOPE_COMPARATOR.md) and this study used Qwen3.8-27B with the pinned weights. The new readers used 543 calls each across 133 public questions, 24 independently written statements and 24 earlier controls, with three seeds per question. The earlier direct-extraction and omission controls added 120 calls. ACES jobs 2624242–2624244, 2624298 and 2624327–2624329 completed. The two new procedures used 321,851 and 223,851 recorded tokens respectively. The two-question reader lost 27 of 399 public responses to incomplete output. The shorter format eliminated these incomplete responses, but it also made more unwarranted commitments.

| Interpretation evaluation | Two questions | Direct |
|---|---:|---:|
| Independently written controls, required / forbidden / optional | 20/24 | 21/24 |
| Separate explicit permission from silence as well | 19/24 | 21/24 |
| Both sides of a contrast correct, three roles | 8/12 | 9/12 |
| Common binary necessity questions | 17/20 | 19/20 |
| Earlier process nominations with definite independent judgments | 19/29 | 15/29 |
| Of those, required | 5/7 | 6/7 |
| Of those, left open | 14/22 | 9/22 |
| Broader grid in public requirements | 73/88 | 65/88 |
| Of those, required | 8/9 | 9/9 |
| Of those, left open | 65/79 | 56/79 |

On the 20 shared binary questions the two earlier readers scored 18 and 14. The new readers were told the specific proposition, while earlier checklist prompts covered several possibilities at once. On the independent 24 statements the two-question reader abstained four times, all on binding statements. The direct reader recognized all 16 binding statements but made three binding judgments on the eight optional cases. These 12 pairs are small and statistically dependent. The results cannot be generalized to domain expertise or calibrated probabilities.

The independent reviewer saw 32 earlier nominations. It deemed 7 required, 22 unstated, and 3 ambiguous. We display the three ambiguous ones and score the other 29. An automatic abstention counts as a miss on a definite reference. Four of those 29 were suggestions drawn from data dictionary lines that the protocol leaves open by rule. On the 25 definite nominations in scientific bullets alone the scores are 15/25 and 11/25. The 88-item grid overlaps this panel, has many negatives and is evaluated separately. A tally of declarations that a property was left open would score 79/88, missing every positive. These outcomes motivate separate counts by role.

**Example of a shared failure.** In the incubation task both readers preserved the no-bypass test, but both called declining transmission under depletion forbidden. Two votes per reader cited the very phrase that required the decline. A verbatim citation can still have its meaning reversed. The selected model contains a resource-limited transfer and an evolving incubation variable. The independent review found both mechanisms represented. A second distinction matters here. The statement restricts *transmission entering the infectious population*. Forbidding all possible effects of the contact input outside this pathway is a stronger interpretation retained by the inherited protection.

## Fixed equations and the cost of overinterpretation

Across 873 numerically eligible parameter realizations, the earlier procedure endorsed 163. The two-question reader endorsed 126, losing 17 from the iodide prohibition and 20 from incomplete interpretation of respiration. The direct reader endorsed 150, losing 17 and gaining four. These counts include multiple starts from the same graph. Neither reader approved any of the eight independently identified conflicts in the 24-equation blinded panel.

| Independent assessment of original anonymous equations | Count | Earlier endorsements | Two questions | Direct |
|---|---:|---:|---:|---:|
| Requested effects represented | 14 | 4 | 2 | 3 |
| Conflict | 8 | 0 | 0 | 0 |
| Unresolved | 2 | 0 | 0 | 0 |

The [obstacle diagnostic](PHASE_C_MECHANISM_SCOPE_DIAGNOSIS.md) matched each earlier failed check to its independent text assessment. Of 20 withheld cases, 10 were blocked only by additional assumptions, 7 still failed a required test, and 3 could not be decided by this comparison. Of those 10, the independent equation review found 9 represented and 1 conflicting. All five previously withheld full-search selections belong to the nine represented cases.

The counterexample was a binocular rivalry alternative. It provided reciprocal inhibition, yet its left hidden response reinforced sustained perception. A different selected model lowered a source of support when perception increased. That realizes self-weakening even though the contribution from the internal coordinate to perception is positive. The [coordinate analysis](PHASE_C_MECHANISM_COORDINATES.md) proves when this sign depends on the definition of a latent state. It reports sensitivity separately from correctness.

A post-selection check of the actual effect sums the products of outward and returning partial derivatives through all hidden states. This quantity is invariant under smooth, invertible changes of hidden coordinates. On the fitted training grids both returns were negative for the selected model. For the contrasting model the left return was small and positive. This identifies the sign of a local contribution. Sustained weakening would require additional evidence at longer lags.

A direct-reader alternative for binocular rivalry passed automatic checks but lay outside the registered training band. Its training and validation errors were 0.579946 and 0.703798, compared with 0.001929 and 0.002334 for the numerical choice. This alternative was outside the 24-equation blind panel. The pipeline retained the accurate forecast and did not endorse it automatically. Training performance determined that decision.

## Implications and safeguards

Keep the roles separate. A proposal can motivate a useful search without becoming an automatic veto. Preserve each requested effect explicitly and record which observation or mathematical argument would witness it. Enforce exclusive wiring only at the level the user specifies. If a physical interpretation is unresolved, retain alternatives and report the gap. No results in this study support replacing the previous checker with either new prompt or using the independent labels in construction.

The graph and selection code uses typed properties and roles throughout. After fixing the interpreted records, hiding system names and scientific text preserved the candidate decisions and grades. This control cannot establish that natural-language interpretation transfers. The initial shortlist, mechanism vocabulary, and experiments were developed with experience on these systems. The blinded assessments are AI judgments and need scientific review. No full physical mechanism identification or zero population false-positive rate follows from these counts.

The [replay instructions](PHASE_C_MECHANISM_SCOPE_REPLAY.md) identify every seal and validation release. The interactive report and offline evidence archive are under `output/mechanism-scope-20261227/` on the research machine. The package includes the public clauses, signed checks, independent explanations, equations, initializations, all training and validation plots, CSVs and a standard-library verifier. It excludes raw provider logs and official test data.
