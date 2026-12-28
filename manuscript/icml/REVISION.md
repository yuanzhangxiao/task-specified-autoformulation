# Reading the ICML revision

This note is for the authors. It is excluded from the LaTeX packages.

## December 28 draft for integration

Read [Problem Formulation](sections/formulation.tex) and [Method](sections/method.tex)
in `appendices.tex`. The original ICML main text and Appendices A--G are
preserved. The two drafts are meant to be integrated after review. They
overlap parts of Sections 3--5 intentionally.

| Draft | Where it belongs | Evidence and scope |
|---|---|---|
| H and I.1 | Problem statement and representation | Separate the deployment contract, mathematical checks and scientific claims. Keep the finite graph guarantee in Appendix A. |
| I.2--I.4 | Construction, selection and revision | [Frozen revision](../../docs/PHASE_C_VERIFICATION_REVISION_FREEZE.md) and [nine-system development comparison](../../docs/PHASE_C_MECHANISM_INTEGRATION.md). The older 28-variant results belong to the earlier procedure. The revised hybrid reuses public graph proposals and a supplied formal reading. |
| I.5--I.6 | Assessment of individual and joint requirements | [Competing explanations](../../docs/PHASE_C_COMPETING_HYPOTHESES.md) and [posterior and confidence set](../../docs/PHASE_C_PATHWAY_EVIDENCE.md). The joint guarantee requires coverage. Preserve the existing, different guarantee for the matched input contrasts. |
| I.7--I.10 | Physical interpretations, evidence and design | [Measurement theory](../../docs/PHASE_C_PHYSICAL_EVIDENCE_THEORY.md) and [controls](../../docs/PHASE_C_PHYSICAL_EVIDENCE.md). Distinguish retrospective clean channels, simulations with a noise law and the three-model intervention example. |

The forecast, joint specification and sensor studies have different data,
units of replication and assumptions. Combining the sections should preserve
these distinctions. In particular the nine-system study does not assign a
causal probability to a hidden state. The final algorithm describes how to
use the assessments where the requisite evidence exists. Each comparison
has its own evaluation.

**Start with the marked copy.** The link on its first page opens a change map. Blue marks additions and substantial revisions. Short deletions have a red strike. When several pages changed together, links take you to the marked ICLR pages after the map. Their footers return to the relevant ICML section. The comparison operates at passage level. The clean copy contains the current argument only.

## What I would review first

| In the clean draft | Decision to review |
|---|---|
| Pages 1–2, Figure 1 | Keep the title, examples, two ambiguities and much of the opening argument. Let the end of an input pulse introduce the new question of when to challenge a specification. |
| Sections 3–4, Appendices A–B | A formal task can constrain paths without specifying the hidden state or its equations. A discrepancy between events can require at least one of several paths. The graph search guarantee covers a finite menu. Nonlinear revision ranks possibilities locally and checks complete trajectories. |
| Section 5, Appendices C–D | Remove the clause being tested before building alternatives. Use Bayesian predictions from the competing graphs to rank observations. The measurement model and matched design give a separate error guarantee. |
| Section 6, Appendices E–F | Keep computational savings, forecast quality and evidence against a restriction as three separate results. Read Table 4 together with the small fixed family control. |
| Appendix G | Retain the earlier glucose case as motivation with its original equations, figure and all five contrasts. It uses an earlier method and different selection rules. |

The clean draft goes into an eleventh page of main text. It deliberately leaves room for the authors to review the arguments before cutting to eight pages. Both versions use the anonymous ICML 2027 style. Check the AI use and impact statements against the whole author team's practice before submission.

## Which findings can carry the paper?

**1. Some fitting decisions can be avoided exactly.** The discrete search agrees with exhaustive enumeration on all 72 finite problems. Separately, applying the same checks earlier saved 130 of 508 candidate fits on the 24 presentations with an enumerable menu. The survivors and ties were the same. These are two different checks. The first verifies the discrete algorithm and the second measures saved fits.

**2. Changing an equation can be worth more than refitting.** With 5,675 versus 5,625 optimizer evaluations after construction, expansion reduced mean validation NMSE by 10.05% relative to longer refitting. This comparison holds the parent fixed. The retrospective sensitivity calculation reweights these forecasts, with no additional fitting. Figure 4 illustrates why preserving a peak can help one response and cost another. The graph edit in Appendix B.3 crosses a training threshold but leaves a timing error. It is a concrete example of the search, with limited numerical benefit.

**3. Fitted predictions can make a test more sensitive.** On 288 new systems, construction detected 126 of 192 true effects against 107 for response magnitude, with three false exclusions each. The prespecified paired comparison includes a second point for detecting history. The gain against a broad fixed family was inconclusive. A small fixed family earned 156 points to the search's 155. Use the result to argue for model-informed testing. It leaves the value of adaptive search over a good fixed family open.

**4. The assessment has a specific meaning.** For a single prespecified input and output, the two exclusions concern no influence and no dependence on past inputs. Even the strongest conclusion leaves the identity and dimension of the hidden mechanism open. The 2.5% guarantee concerns the chance of excluding the truth under the stated assumptions. The 82.23% figure concerns expected utility under the working alternative with exact ranks and symmetric tie handling. Neither number is a posterior confidence assigned to a discovered state.

## How the review concerns changed the paper

| Concern in the reviews and replies | Where the draft responds | What remains open |
|---|---|---|
| Counting a requirement enforced during search as a discovery | Sections 3, 5 and 6.3 separate a path check from an intervention test. The clause under assessment and any equivalent constraint are removed. | Arbitrary scientific prose, pathway sign and identity of a particular mediator are outside the guarantee. |
| Identifiability of latent mechanisms | Section 2 relates the work to coordinate discovery and nonlinear identifiability. Section 3 gives an exact rescaling example. Appendix F includes systems with observationally indistinguishable interventions. | Matching observations cannot identify a unique latent coordinate. |
| What changed during search and which component helped? | Section 4, Tables 1 and 10, Figure 4 and Appendix B.3 give the route, equations, fitted coefficients, motivating errors and ablations. | Refitting and expansion use similar realized evaluation counts. They do not have identical elapsed time. |
| Seed sensitivity, a manual reference and the role of a task specification | Appendix E reports every presentation, distinct model counts and changes under different information. Appendix F compares constructed and fixed alternatives. | The old three-seed examples describe the earlier stochastic method. The paired presentations and the fixed predictive alternatives answer different questions. |
| Breadth, corrected reactor data, privileged sensors and auxiliary inputs | Table 7 lists deployment information. Appendix E states what changed, how the device sensors were chosen, and which tasks use different observation sets. The paper reports 28 presentations, 16 numerical panels and shared simulators. | These are familiar systems. A renamed task is not an independent test of transfer. |
| Budget, scale, noise, sparsity and sensitivity to specification errors | Appendices A–F give search bounds, operating budgets, noisy basins, the Gaussian study and matched interventions. | The earlier scaling and sparse-observation runs used different procedures. There is no current broad scaling or sampling-density claim. |
| D3, GPT-5.6 Sol and fair comparison | The old leaderboard is retired. Section 2 corrects the description of D3. Appendix G supplies the Sol setup where its earlier result remains. | External comparisons and the expanded suite are deferred. |

## Integrating the external comparisons later

Place a matched comparison next to Table 2 only after checking observation permissions, starting information, train/validation/test use, forecast horizon, model selection, sampling interval, failures, budget and normalization. Report a common subset if the suites differ. Keep the 144 previously reserved forecasts identifiable separately from the 24 basin forecasts on newly fixed schedules. Preserve the published aggregate weights and separate any new evaluation.

The historical D3 reply describes an incremental update in the released implementation at `ee86212` for both fitting and rollout, with GPT-OSS-120B, five generations, one generation call per round, 8,192 output tokens and validation selection. Recheck the adapter used by any new study before giving it that description. Do not reuse the older global ranking, three-seed averages or pre-pruning scores for the frozen method.

## Evidence and corrections

- [Forecast protocol](../../docs/PHASE_C_FORMAL_FREEZE.md), [primary evaluation](../../docs/PHASE_C_FORMAL_TEST.md) and [ablation study](../../docs/PHASE_C_FORMAL_ABLATIONS.md)
- [Assessment plan](../../docs/PHASE_C_CONSTRUCTED_PLAN.md), [methods](../../docs/PHASE_C_CONSTRUCTED_METHOD.md), [receipts](../../docs/PHASE_C_CONSTRUCTED_RECEIPT.md) and [results](../../docs/PHASE_C_CONSTRUCTED_RESULTS.md)
- [Build instructions and checks](README.md)

Counting the true labels excluded in each saved decision gives **two** errors for the broad-family whole-event permutation control, one no-effect case and one current-only case. The earlier narrative table listed one. Table 13 and the research note now both use two. The three primary rows are unchanged. No forecasts, decision records or benchmark files were altered.

For the page-limited version, keep the opening, the path disjunction, the revision score, the two statistical guarantees, the strongest control and a failure example. Move the long graph pseudocode and the second forecast figure to the appendix, condense related work and use the existing proof cross-references. Protect the distinctions between structural compliance, numerical accuracy and hypothesis testing when shortening.
