# Which Autoformalism pipeline should I use?

31 December 2026 · [Earlier 48 systems](PHASE_C_SCRATCH_TRANSFER_RESULTS.md) · [Separate 48-system follow-up](PHASE_C_PROTECTED_FUNCTIONS_RESULTS.md) · [48 new systems with forecast protection](PHASE_C_ROBUST_TRANSFER_RESULTS.md)

[Roles](#who-revises-the-graph) · [36 functions](#the-36-functions) · [Official results](#official-28-variant-method) · [Nine systems](#nine-system-development-path) · [LLM experiments](#the-later-language-experiments) · [History](#earlier-releases)

**Use the December 23 method to reproduce the official result. Use the
December 28 freeze as the reference for new discovery work.** For experiments
with LLM function proposals, use the [protected continuation](PHASE_C_PROTECTED_FUNCTIONS_REPLAY.md)
in `routed` mode after completing the deterministic library. It lets the
algorithm address missing input paths. The LLM can propose functions on
existing paths. For a smaller graph and training-selected forecast backups,
add the [combined continuation](PHASE_C_ROBUST_TRANSFER_REPLAY.md).
Earlier defaults and forecasts remain unchanged.

To see which checks and fitting methods can change a decision, use the
[integration audit](PHASE_C_INTEGRATION_AUDIT.md) and its
[source register](PHASE_C_INTEGRATION_AUDIT_REGISTER.md). The
[proposed repair study](PHASE_C_INTEGRATION_PLAN.md) is a plan for a later comparison.

| Purpose | Identity and status | What the result means |
| --- | --- | --- |
| Reproduce the official 28-variant result | [`formal-open-loop-1`](PHASE_C_FORMAL_FREEZE.md) · **frozen and evaluated** · construction `528de3e0`, freeze code `36ed7dfa` | Deterministic, given formal interpretations. Mean NMSE **0.009896** on validation and **0.073730** on test. |
| Start a new discovery study | [`phase-c-verification-revision-v1`](PHASE_C_VERIFICATION_REVISION_FREEZE.md) · **frozen Git tag** · `a5be392b` | Nine familiar systems, development validation. **0.007246** with algorithmic initialization, **0.008992** with cached Qwen proposals. Both use deterministic graph revision. |
| Reproduce the v2.5 entries | [Registered comparison](PHASE_C_MATCHED_FUNCTION_PLAN.md) · **prepared entries** · forecast exporter `385fcfbe` | Four initial LLM requests, deterministic revision, no further LLM calls. Training replays passed. No official v2.5 forecast score in this record. |
| Replay the original LLM function experiment | [From-scratch comparison](PHASE_C_SCRATCH_TRANSFER_RESULTS.md) · **experiment** · policy `7da3955a` | On 48 fresh synthetic systems, mean NMSE **0.029879** for the frozen hybrid, **0.028444** with deterministic function search and **0.028467** with conditional LLM invitations. Keep the reference frozen. |
| Explore new functions while preserving the library fit | [Protected continuation](PHASE_C_PROTECTED_FUNCTIONS_RESULTS.md) · **experimental** · procedure `4106a392`, standalone `ad4315e2` | On 48 additional systems, mean NMSE **0.091428** for broader invitations versus **0.091609** for the same number of extra library fits. With separate routing, graph repair scored **0.074304** versus **0.093210** for matched restarts. |
| Simplify a fitted graph and protect forecasts | [Robust transfer](PHASE_C_ROBUST_TRANSFER_RESULTS.md) · **experimental** · `88baab10` | On another 48 unfamiliar systems, routed **0.823208**, same equations with backups **0.464238**, reductions with backups **0.415789**. The backups leave valid predictions alone and receive no scientific credit. |
| Ask an LLM for another graph after fitting | [Graph dialogue](PHASE_C_DISCOVERY_LLM.md) · **separate opt-in experiment** · `867ba0c9` | The scripted example exercised this path. The matched function study kept it off. No estimate of its incremental forecast value from that comparison. |

**Read across comparable rows only.** Lower normalized mean squared error
(NMSE) is better. The official suite, the nine development systems and the
synthetic panels differ in tasks, scoring and prior exposure. A tag fixes
code. A registration fixes a procedure for a study. A sealed forecast
fixes a particular fitted model. Only a scored forecast gives a performance
number for that evaluation. The labels v2.1, v2.3 and v2.5 identify benchmark
releases. The solver has its own release history.

## Who revises the graph?

A graph says which quantities exist and which can affect a rate. A function
specifies how signals already present in that rate combine. For example, if
a rate has never had access to a load, adding that input or a memory of it
is a graph change. If the rate already uses the load, fitting a saturating
response can be a function change.

The optional graph dialogue asks whether showing an LLM the fitted
failure can elicit a useful dependency that the deterministic editor missed.
Only the algorithm can admit and select that proposal. The distinction
matters because every additional graph competes for a limited fitting slot.

| Stage in the hosted CLI | Algorithm's job | LLM's possible contribution |
| --- | --- | --- |
| Initial construction | Build candidates, check them, allocate up to 40 starts and fit coefficients | With `--model ID`, four initial sketches from public information. Without it, the request can supply no sketches or four cached ones. |
| Graph revision | Inspect unmet requirements and numerical evidence. Generate graph edits, fit, protect commitments and select. Up to 20 further starts. | None by default. `--llm-feedback` allows up to two additional requests using the fit. In each ten-start batch, an accepted suggestion can take one two-start slot from deterministic alternatives. |
| Optional function search | Check refitting and the existing library, choose a rate and drivers, construct arguments, compare joint refits. Up to seven extra starts. | `--function-expansion library` uses no LLM here. `--function-expansion auto` allows **one** request with up to three expressions in `T` if the evidence qualifies. |
| Acceptance | Check numerical replay, bounds, binding requirements and improvement. Retain the incumbent when a trial fails. | No LLM decision. |

For the original fixed-budget experiment with **initial proposals and
conditional functions**, use the
[worked example](PHASE_C_FUNCTION_REVISION.md#running-a-fit) with an empty
`sketches` list in the request.

~~~bash
python scripts/run_experiment.py discover fit "$packet" "$request" "$run" \
  --order static --model gpt-oss-120b --repetition 0 --function-expansion auto
~~~

For the newer experiment, [complete the library first](PHASE_C_PROTECTED_FUNCTIONS_REPLAY.md#one-public-problem).
The separate `scripts.protected_functions.single continue` command can
then spend up to three additional starts. Choose `--mode routed` to apply
the structural diagnosis as well as the broader invitation. The command
defaults to `protected`, which uses the original invitation sites.

After a verified routed result, `scripts.robust_transfer.single continue`
can spend three more nonlinear starts, screen simpler structures and
prepare numerical alternatives from training alone. This step uses no
additional LLM calls. `scripts.robust_transfer.pathways model` separately
[shows formal support and any remaining input conflicts](PHASE_C_ROBUST_TRANSFER_PATHWAYS.md).
`scripts.robust_transfer.single forecast` records which model actually
served each request.

The commands can pause for cached replies. The worker and fitter can exchange
successive requests. `--order feedback` controls an **algorithmic ordering**
in the non-hosted path. The separate `--llm-feedback` flag enables graph
dialogue. The hosted comparison used static ordering.

The [scripted demonstration](PHASE_C_MATCHED_FUNCTION_RESULTS.md#which-language-calls-did-we-test)
turned on both optional stages. The scripted responder supplied a missing
load input and a damped feedback loop. **The algorithm's own graph edit won.**
The later scripted function `T*exp(-T**2)` won the function comparison.
That example establishes that the exchanges work. It cannot measure the
benefit of a live LLM proposing graph revisions.

## The 36 functions

A primitive here is a named scalar operation with one argument. The
[request builder](../scripts/function_revision/exchange.py) takes the
intersection of the [numerical parser](../scripts/open_expansion/formula.py)
and the [bounded solver implementation](../scripts/coupled_revision/operators.py).
Of 40 parser names, four lack that solver path here, namely `cbrt`, `gamma`,
`gammaln` and `digamma`. This gives 36 by implementation coverage. There
was no experiment optimizing the size of the vocabulary.

| Group | Count | Exact names advertised to the proposer |
| --- | ---: | --- |
| Trigonometric, inverse and sinc | 7 | `sin` `cos` `tan` `asin` `acos` `atan` `sinc` |
| Hyperbolic and inverse | 7 | `sinh` `cosh` `tanh` `asinh` `acosh` `atanh` `sech` |
| Exponential and logarithmic | 7 | `exp` `exp2` `expm1` `log` `log1p` `log2` `log10` |
| Magnitude, root and smooth response | 4 | `abs` `sqrt` `sigmoid` `softplus` |
| Gaussian and error functions | 7 | `erf` `erfc` `erfcx` `erfi` `erfinv` `ndtr` `dawsn` |
| Ordinary and modified Bessel functions | 4 | `j0` `j1` `i0` `i1` |

Here `sinc(T)` is sin(T)/T with value 1 at zero. `ndtr` is the standard
normal cumulative distribution and `dawsn` is Dawson's integral. The model
can combine these operations with arithmetic, powers, parentheses and
constants. The 36 names are building blocks. The number of possible
expressions is much larger, and different expressions can describe the same
shape. For example, `sigmoid(T) - 0.5 = 0.5*tanh(T/2)`.

**The seven earlier forms, 18 arguments and 36 operations count different
things.** The [deterministic library](../scripts/function_revision/screen.py)
uses `T`, `sin(T)`, `tanh(T)`, `asinh(T)`, `T/(1+abs(T))` and
`T**2/(1+T**2)`. These six cover the earlier seven up to sign and gain,
since the two opposite Hill responses coincide up to sign after centering.
The [argument search](PHASE_C_FUNCTION_ARGUMENTS.md)
can bind a proposed function to up to 18 patterns, including sums, products,
squares, interactions and ratios of one or two bounded signals. It screens
settings on a finite grid. In an actual request the LLM proposed
`tanh(T**2)` and the algorithm chose `T = 1.25*X - 5*Y`. In another it chose
`T = -0.75*X - 0.75*Y + 0.375*X*Y` for a shifted softplus.

The [runtime](../scripts/function_arguments/terms.py) allows one centered,
scaled correction to an existing rate. It jointly fits its gain and the
old coefficients. Proposals are limited to 512 characters. The parser
limits expression trees to 128 nodes and depth 24. Proposals must pass
domain checks over the bounded driver box. For example, `log(T)` fails
around zero, while `log(1+T**2)` can pass.
Some special functions use bounded approximations. The parser never grants
arbitrary code execution. This is expressive for scalar shapes such as
saturation, asymmetry, peaks and oscillation. It cannot create a missing
state, independent delay, new driver, or arbitrary multivariate law.

### How much of the vocabulary did we use?

This retrospective count covers [207 matched replies](PHASE_C_MATCHED_FUNCTION_RESULTS.md#what-did-the-models-supply)
across three proposers. It uses the recorded outer expressions before
substituting the runtime's arguments.

| Stage | Expression instances | Distinct normalized strings | Distinct unary names out of 36 |
| --- | ---: | ---: | ---: |
| Usable new suggestions | 370 | 193 | 18 |
| Received at least one fit | 201 | 112 | 16 |
| Selected over the other candidates in their run | 58 | 35 | 12 |

The selected expressions used `exp`, `erf`, `tanh`, `abs`, `sin`, `atan`,
`log1p`, `log`, `cos`, `asin`, `asinh` and `softplus`. Of the 58, 18 used two
or more distinct unary names and seven needed none. Arithmetic alone can
produce nonlinear corrections. Some different strings express equivalent
shapes. Selection is a training decision. It does not certify that a
suggestion was novel or that it improved forecasts.

To reproduce this count, use the matched study's `analysis/common.json`
(artifact digest `2b8c9bab6658eb3eefaaa19f0d0a5c44fe52450d4d6fd3193c3a938b1361a50a`).
For each [opportunity](../scripts/function_comparison/quality.py), count
each normalized operation once per reply, even if fitted at multiple
settings. Use the distinct operations in its proposal trials for the
second row and the winning operation when `proposal_won` for the third.
Pool string sets and intersect the parsed function names with the advertised
list. The first row already excludes invalid suggestions, within-reply
duplicates and literal library matches. Unused names on this panel may
still be valuable elsewhere.

**When to ask.** The [ordinary rule](PHASE_C_FUNCTION_REVISION.md#what-prompts-an-invitation)
requires at least three distinct training designs and a stable refit.
A flexible local probe must show repeatable error reduction beyond moving
the old coefficients and trying the deterministic library. At least two
designs must individually improve beyond the larger of 0.0001 NMSE and 5%
of the comparator mean. The mean gain must exceed that floor and one
paired standard error. This screens for useful requests. It neither proves
that the existing family is insufficient nor proves adequacy when it stops.

## Official 28-variant method

Five benchmark groups supplied 28 presentations of 16 numerical panels.
A [supplied interpretation](PHASE_C_FORMAL_TASKS.md) maps the public
statements to formal roles. The primary algorithm constructs, fits, expands
and protects responses without a live LLM. The registered reporting unit is
the **presentation**, so alternative names for the same data count again.

| Evidence for the frozen primary | Events scored | Presentation mean NMSE | Equal numerical panel mean |
| --- | ---: | ---: | ---: |
| [Training reproduction](PHASE_C_FORMAL_TASK_RESULTS.md) | 408/408 | 0.00891053 | 0.00780390 |
| [Official validation](PHASE_C_FORMAL_VALIDATION.md) | 108/108 | 0.00989615 | 0.00866815 |
| [Official test](PHASE_C_FORMAL_TEST.md) | 168/168 | 0.0737301 | 0.0645286 |

The primary issued every test forecast without fallback. Two fast hard-device
inputs, each shown twice, accounted for **71.7%** of total test error. The
median event NMSE was 0.004298. Scientific judgments remained unresolved.
Passing a graph check alone cannot establish that a physical mechanism has
been recovered.

| [Registered controls](PHASE_C_FORMAL_ABLATIONS.md) on the same 28 presentations | Validation NMSE |
| --- | ---: |
| Constructed parent | 0.011031 |
| Longer refit of existing equations | 0.011009 |
| Through deterministic equation expansion | 0.009903 |
| Also allow focused refitting | 0.009901 |
| **Frozen primary, including intervention repair** | **0.009896** |
| Drop individual feature protection | 0.009837 |
| One additional feature-directed pass | 0.009816 |
| GPT-OSS-20B alone in round 1 or round 2 | 0.010346 / 0.010039 |
| Library and GPT-OSS-20B in round 1 or round 2 | 0.009896 / 0.009896 |

Most validation improvement came from equation expansion. Some controls
had slightly lower validation NMSE. The registered primary stayed fixed
for the test. The registration and construction pin are in
[`phase_c_formal_evaluation_v1.json`](../configs/phase_c_formal_evaluation_v1.json).

## Nine-system development path

These are the nine clean, dense, named, hard systems from the expanded
suite. The first stage split each system's **training** events in half.
Each half fit predicted the other eight events, for 144 predictions.

| [Constructor](PHASE_C_FEEDBACK_PATHS_RESULTS.md) | Original ranking | [Earlier protected ranking](PHASE_C_HYPOTHESIS_SELECTION_RESULTS.md) |
| --- | ---: | ---: |
| Historical replay, including fallback | 0.383759 | — |
| F · input-driven hidden states | 0.271715 | 0.285536 |
| D · allow feedback from targets to hidden states | 0.242673 | 0.269944 |
| H · allow Qwen graph proposals to occupy up to 8 of 20 slots | 0.150690 | 0.315571 |

Qwen3.8-27B supplied proposals from the public text and roles. It did
**not** receive these fitted errors. For H, four of the 18 half fits
switched to a different incomplete candidate. Those four switches account
for the entire increase from 0.150690 to 0.315571. This motivated separate
reporting of numerical winners and scientific alternatives.

The following studies used **all 16 training events** per system and
**four development validation events** per system, 36 in total. Prior
development findings informed later choices.

| Development study | Mean validation NMSE | What changed |
| --- | --- | --- |
| [Joint construction](PHASE_C_JOINT_CONSTRUCTION_RESULTS.md) | H 0.090600, J 0.081842 | J constructed several requirements together. Each used 20 slots. |
| Extra numerical recovery on those structures | H 0.087867, J 0.071405 | More fitting can help even with the graph held fixed. |
| Pool both searches | 0.077197, with recovery 0.066437 | Forty slots plus optional recovery. This spends more than either search alone. |
| [Process evidence](PHASE_C_PROCESS_EVIDENCE_RESULTS.md) | Refit 0.066194, new structures **0.006691** | Same attempted fit count in the extra round. Three systems drove the gain. |
| [First verifier feedback](PHASE_C_VERIFICATION_FEEDBACK_FIRST_PASS.md) | Fixed order 0.020602, adaptive 0.021442 | Starting with the combined pool. A missing proposal score had been treated as zero. |
| [Corrected exploratory replay](PHASE_C_VERIFICATION_FEEDBACK_RESULTS.md) | Refit 0.066186, fixed and adaptive both 0.006691 | Reused the combined pool and recovery. This was a separate follow-up. |

The [stronger verifier](PHASE_C_FLOW_VERIFIER_RESULTS.md) also examined
already fitted candidates, including a 136-condition study. Changes to
the scope of a claim or its evidence do not by themselves change a forecast.

### The December 28 freeze starts from scratch

The [integrated comparison](PHASE_C_MECHANISM_INTEGRATION.md) starts from a
packet and cited reading. It does not inherit the large combined pool above.
The frozen procedure uses a fixed order of edits. Four of nine systems in
each mode triggered 20 extra starts each. The other five kept the parent.

| Initial proposals | No second round | Refit only | **Revise graph** | Executable / whole reading after revision |
| --- | ---: | ---: | ---: | --- |
| Algorithm alone | 0.071808 | 0.069804 | **0.007246** | 9/9 and 2/9 |
| Algorithm with four cached Qwen sketches | 0.075663 | 0.073660 | **0.008992** | 9/9 and 2/9 |

The three policies used 360, 440 and 440 starts respectively per mode. A start
has at most 108 objective evaluations. Matching start counts does not
guarantee identical compute. Seven systems ended with the same fits in both
modes. The Qwen arm improved the laser and displaced a better proposal on
binocular rivalry. The improvement from structural revision is much clearer
here than any advantage of a particular initial proposer.

**A pass on all executable clauses is narrower than a complete reading.**
Only two systems per mode had support for the full reading. Later physical
measurements were downstream of selection. This freeze applies to dense,
clean, driven tasks with one or two measured targets, shared hidden preparation
and supported formal claims. See the [freeze record](PHASE_C_VERIFICATION_REVISION_FREEZE.md).

## The later language experiments

### Changing the initial proposer

The [hosted comparison](PHASE_C_MATCHED_FUNCTION_RESULTS.md#initial-proposals-in-end-to-end-public-runs)
ran nine systems × three repetitions per model. It used the same graph
rules and budgets. Each model had 108 initial requests. Values below are
**training** NMSE on full fits. The last two columns are follow-ups to the
very same fitted graphs.

| Proposer | Parsed initial replies | Graph fit used for v2.5 | After deterministic function search | After allowing a function request |
| --- | ---: | ---: | ---: | ---: |
| GPT-OSS-120B | 45/108 | 0.01166120 | 0.01024773 | 0.01024608 |
| Gemma-4-31B-it | 102/108 | 0.01255536 | 0.01137215 | 0.01137050 |
| Qwen4-35B-A3B | 106/108 | 0.01437347 | 0.01157814 | 0.01156752 |

The v2.5 primary entry is `orion_static.gpt-oss-120b.common`, with all
three repetitions. It stops at the **graph fit** column. Its model profile
was prespecified. GPT-OSS had 59 truncated initial replies and 23/27 final
graph fits identical to the earlier deterministic result. A good score can
come from the deterministic alternatives. The [2,880 sample submissions](PHASE_C_MATCHED_FUNCTION_RESULTS.md#scope-of-verification)
checked file format and replay on training schedules. They supply no
held-out performance estimate.

### Changing which functions get requested

In the [matched comparison](PHASE_C_MATCHED_FUNCTION_RESULTS.md), all
proposers saw the same starting graph per system. The budget for the
library and for the LLM alternative was matched within each comparison.
These GPT-OSS-120B means cover three repetitions. The public row uses
training data, and its parents differ from the end-to-end table above.

| Panel | Invited systems, ordinary / broader | Library | Ordinary invitation | Broader library | Broader invitation |
| --- | ---: | ---: | ---: | ---: | ---: |
| Fresh synthetic transfer, 8 | 0 / 4 | 0.05772314 | 0.05772314 | 0.05772314 | 0.05772348 |
| Supplied graph, 12 related laws | 6 / 11 | 0.00767702 | 0.00566926 | 0.00767278 | 0.00566390 |
| Earlier synthetic construction, 8 | 0 / 4 | 0.24985001 | 0.24985001 | 0.20902263 | 0.20648485 |
| Public systems, 9, training only | 1 / 4 | 0.00969676 | 0.00968494 | 0.00969676 | 0.00968356 |

The ordinary rule helped on some supplied graphs. On the eight fresh systems it
spent no requests, so that equality says nothing about the quality of a
function *if asked*. Across the three proposers, 117 additional synthetic
replies under broader invitations yielded two individual material gains.
**Zero of 39 system–proposer means** cleared both 0.0001 NMSE and 5%
after averaging repetitions. There were 11 smaller improvements, four
regressions and 24 ties. The later comparison below revisits the
invitation rule. Graph dialogue remains a separate experiment.

### Building the equations from scratch

The [December 30 comparison](PHASE_C_SCRATCH_TRANSFER_RESULTS.md) used
48 additional unfamiliar systems in 24 families. Each hybrid repetition
started from a public description, formal requirements and 12 training
trajectories. The frozen hybrid, deterministic continuation and successor
shared the same initial GPT-OSS-120B replies and fitted graph. All graph
revisions were algorithmic.

The successor reduced mean forecast NMSE by 4.73% relative to stopping
at the frozen hybrid. The library reduced it by 4.80% with the same
number of extra fitting starts. The algorithm requested 24 function
replies on nine systems. Against the matched library the successor
improved one system, tied 45 and worsened two. The invitation rule
remains experimental.

### Keeping the completed library fit

The [follow-up](PHASE_C_PROTECTED_FUNCTIONS_RESULTS.md) explains why
the [original five largest errors](PHASE_C_FUNCTION_GATE_DIAGNOSTIC.md)
never triggered an LLM function call. A local change failed to help
across training designs. In 14 of 15 fits a necessary input was absent
from the affected output's graph. Asking anyway did not yield an
acceptable function on these problems. Algorithmic edits improved three.

On a separate 48-system panel, the protected and broader LLM searches
were both within 1% of their respective matched deterministic searches
on mean NMSE. Broader invitations retained 30 language terms on 16
systems. On this panel the algorithmic constructor plus library achieved
the lowest mean. Routed repair achieved the lowest median. Every new
graph gain was on a single-output system with an optional input.
We retain the LLM as an experimental source of alternative hypotheses.

On a third 48-system panel, [ordered backups and simplification](PHASE_C_ROBUST_TRANSFER_RESULTS.md)
reduced mean error by 49.49% relative to routed. Backups alone improved
all 48 failed forecasts and preserved all 528 valid primary forecasts.
The smaller search reduced 71 of 144 equations. Its 4% advantage over a
matched full-graph search was concentrated in two systems. Comparisons
across these three panels measure different systems and difficulty levels.

## Earlier releases

These are the earlier pipeline milestones and the component experiments
that the current terminology refers to. A freeze fixes the scope described
in that row. A development result does not supersede an official result.

| Date in 2026 | Method and disposition | Evidence at that stage |
| --- | --- | --- |
| Through August | Phase 1 and Phase B · historical `experiments-v1` through `experiments-v21` | Proposer and judge, bounded fitting, pruning and beam search with validation selection. [Phase B](PHASE_B_RELEASE_INTEGRATION.md) adds 40 cells to six historical benchmarks. `experiments-v21` (`0b017b13`) pins the benchmark and replay release. See its [separate endpoints](PHASE_B_FINAL_EVALUATION.md). There is no common Phase C score for these engineering tags. |
| September | [Fitter freeze](FITTER_FREEZE.md) · component only | Retained collocation followed by feasibility screening and refinement where supported. The [LLM asset freeze](FROZEN_ASSET_MANIFEST.md) separately preserved a candidate pool. Neither is a new end-to-end forecast. |
| Nov 9 | [`iclr-2027-phase-c-method-v1`](ICLR_2027_PHASE_C_METHOD_FREEZE.md) · tag `e8b23927` | GPT-OSS-120B saw a fitted parent and revised the structure on T2-easy. [Meal memory](ICLR_2027_FROZEN_PHASE_C_RESULTS.md) improved pooled validation NMSE from 1.605 to 1.536 but worsened fasting from 0.490 to 1.620. It used eight minutes of observations for initialization. |
| Dec 6 | [`phase-c-public-forecast-rehearsal-v1`](PHASE_C_PUBLIC_FREEZE_REHEARSAL.md) · tag `c68ce1cb`, procedure `e615609` | Deterministic public rehearsal. CSTR-hard validation 0.002188. Abstained on T2-easy. |
| Dec 11–12 | [Reference refits](PHASE_C_REFERENCE_REFITS.md) and [automatic construction](PHASE_C_AUTOMATIC_CONSTRUCTION.md) · development | Given equations, least squares reached the 10% reference margin on 5/6 and constrained fitting on 2/6. With construction and reviewed mappings, validation was 0.012107 on T2-easy, 0.000581 on CSTR-hard, 2.01×10⁻⁸ on CSTR-easy and 0.0000268 on basins. |
| Dec 17–18 | [Joint rehearsal](PHASE_C_JOINT_REHEARSAL.md) and [matched protected revisions](PHASE_C_MATCHED_REVISIONS.md) · development | Early abstentions included 16/16 T2-easy events. In the later matched study the issued-forecast mean changed only from 0.01365143 to 0.01365070. The existing policy was retained. |
| Dec 19 | [Protected fitter](PHASE_C_ORION_FREEZE_RESULTS.md) · API `cd751f16` | Training omissions on five packets. Recovery increased coverage from 42/70 to 50/70. CSTR-hard mean fell from 0.018077 to 0.011254. |
| Dec 19 | [Portable research freezes 1 and 2](PHASE_C_ORION_BLIND_TRANSFER.md) · `38bcfb5a`, `1b06050b` | First challenge 0/24 issued, error undefined. Second, **different** synthetic challenge 24/24, mean 0.000380. On a [harder panel](PHASE_C_ORION_MATCHED_TRANSFER.md), 40/48 issued, 0.052992 without residual edits and 0.053310 with them. |
| Dec 19 | [Portable research freeze 3](PHASE_C_GRAPH_RELEASE.md) · `4e994af9` | Added export guards. [Fresh synthetic challenge](PHASE_C_ORION_FINAL_TRANSFER.md) 40/48 issued, mean 0.034459 on ten complete systems. A later [allocation control](PHASE_C_ORION_MATCHED_ALLOCATION.md) varied how four further fitting slots were spent. |
| Dec 20 | [Forecast all](PHASE_C_ALL_FORECASTS_RESULTS.md) and [shared graph choice](PHASE_C_SHARED_GRAPH_RESULTS.md) · development | Public training omissions. Earlier 208/408 issued at 0.03128. Full coverage including fallbacks scored 0.104774. With 408/408 throughout, the public panel scored 0.082249 and shared choice 0.070942. |
| Dec 20 | [Feedback families v3 and v4](PHASE_C_ORION_NESTED.md) · component study | Signed feedback case, omitted-training mean 0.71584 for v3, 0.39611 for v4, 0.41517 for nested selection. These are oscillator families within the constructor. |
| Dec 21–22 | [Full training](PHASE_C_FULL_TRAINING_REHEARSAL.md) and [coupled revision](PHASE_C_COUPLED_REVISION_RESULTS.md) · development | Across 28 presentations, training 0.010014 initially, 0.009912 after refit, 0.008825 with deterministic revision and 0.008826 allowing GPT-OSS-20B to compete. |
| Dec 22 | [Simpler protected fits](PHASE_C_PROTECTED_REHEARSAL_RESULTS.md) and [extra feature pass](PHASE_C_FEATURE_REVISION_RESULTS.md) · development | Training 0.009074 for the simpler primary. Two changes together gave 0.008916. A separate pass yielded 0.008786 and 13 additional complete feature passes. The official formal run used newly declared inputs. |

### Where the function interface came from

| Component comparison | What it measured |
| --- | --- |
| [Equal expansion](PHASE_C_EQUAL_EXPANSION_RESULTS.md) | On 72 synthetic laws, forecast means were 0.024457 for the existing library, 0.018876 deterministic expansion, 0.023802 GPT-OSS-20B and 0.019879 combined. |
| [Open expressions](PHASE_C_OPEN_EXPANSION_RESULTS.md) | Separate 72-equation comparison. Combined 0.002521 versus deterministic 0.003003. Giving the deterministic search more blocks under the common time allowance reached 0.002239. |
| [Choosing arguments](PHASE_C_SHAPE_ARGUMENTS_RESULTS.md) | With identical 20B suggestions, selecting arguments from trajectory changes improved forecast error from 0.012108 for a sum or product to 0.006896. Ranked preset operations reached 0.000413 on these examples. |
| [Scripted function control](PHASE_C_FUNCTION_REVISION.md#exploratory-checks-on-29-december) | Library 0.007677 versus scripted answers 0.002989 on the 12 supplied graphs. The same suggestions were returned on every call. On eight constructed systems no request fired. Live model results are in the matched comparison above. |

### Reading older names

* The 21 `experiments-v*` tags cover reproducibility and implementation
  history. Tags 1–5 concern the early search and judge, 6–9 native D3,
  10–13 SINDy and model comparisons, 14–18 schema and input handling,
  19–20 rebuttal tooling, and 21 Phase B. Use `git tag -n1 --sort=version:refname`
  to inspect them.
* F, D, H and J are **comparison arms**. The H arm of the earlier nine-system
  comparison and the hybrid mode of the later freeze have different budgets.
  Likewise, a fixed set of candidate equations scored under a different
  selector is a selection experiment.
* The [discovery CLI](PHASE_C_DISCOVERY_INTERFACE.md) and
  [hosted model settings](PHASE_C_DISCOVERY_LLM.md) explain execution. For
  reproduction, keep the named method, interpretation, data release,
  budget, model profile, cached responses, and scoring convention together.
  A fresh response can differ even with the same sampling seed.
