# Are functions worth requesting after fitting?

**29 December 2026. Development registration before live collection.** Use the
[discovery method](PHASE_C_DISCOVERY_LLM.md) and [extension](PHASE_C_FUNCTION_REVISION.md)
at `7da3955a4667d609b41c897ac7d702586c639d24`. No new official validation,
challenge or test schedules or outcomes. No new LLM graph revisions. In
particular, leave `--llm-feedback` off everywhere. Keep all language failures.
Separate these experiments from announcing or scoring a benchmark.

## Three registered models

Use exactly [the worker settings](../configs/discovery_language_models_v1.json)
and the earlier five-attempt limit for explicit HTTP 429 refusals. Wait at
least 45 s before retrying a refusal in this shared service. One serial queue
per model initially. No new draws after an answer, truncation or ambiguous
transport result. Report any unresolved infrastructure separately. Use
gpt-oss-120b as primary and gemma-4-31b-it and qwen4-35b-a3b as sensitivity
checks. Qwen4 thinking is off. Three repetitions, indices 0, 1 and 2. Keep
the registered 1,760-token cap across models despite the earlier truncation
warning. Count truncation as a missed opportunity. This measures performance
under this cap including differences in reasoning cost. Keep the generation
service separate from local single-threaded numerical work.

### Whole discovery runs

On each of the nine clean hard public packets from the 28 December training
lock `43a937157f05591bfbeaa2defe2b193a8cc79f07441c663ba6ca8a2ef4966f7c`,
reuse the supplied reading without sketches. Collect the four initial
proposals for every profile and repetition (324 requests). Fit on all 16
events. Leave graph editing deterministic, 40 initial starts and up to
20 revision starts, 108 evaluations each. The primary pipeline entry
proposed for the external comparison is `orion_static.gpt-oss-120b`, with
repetitions `.s0` to `.s2`, in the common budget. Report both common and
published budgets per language model. No function extension in that entry.
Report packet-level resource use including preparation, fresh process CPU
through selection and export, and service work separately. Credit the same
completed discovery fit under both budgets if it fits within 1,500 Mac CPU
seconds, otherwise record no common-budget model. Interrupted work requires
explicit accounting. Never pick a repetition by error.

Separately run the function screen after these initial fits. Only when it
invites, use that fit's model and repetition, sharing the same original
checkpoint with the library comparison. The question here is whether the
fitted result improves within that pipeline. Parents may differ. Report
training results only. This additional work is outside the primary entry.

## Controlled comparison of function suggestions

Hold the graph, parameters at entry, all evidence, invitations and numerical
constraints fixed across the three models and repetitions. Retain all cases
including ineligible ones. Compare four policies to the same parent.

1. **Library** uses the ordinary refit and deterministic search, spending
   the final three slots only where the ordinary rule would invite.
2. **Standard** follows the same rule and uses one language reply to compete
   for those final slots. Use the same code to determine admission.
3. **Broader library** reopens the sites below with the same up-to-three
   additional deterministic options. No language request.
4. **Broader invitation** reopens those same sites and lets one language
   reply compete as in standard. On standard invitations the two rules share
   exactly the same answer and trials. Never resample an answer for another
   policy. Each model's seed is 5001 plus 10,000 times repetition.

At most seven additional starts per policy, including one refit and up to
two batches of three. Retain the argument search, full-domain checks,
repeated improvement for each candidate, nonlinear fit, contribution check,
binding and event protections, admission and fallback unchanged. Distinguish
extra library work from a marginal gain due to the language reply.

### What the broader policy may reopen

* An ordinary stable search with an identified site which stopped at
  `no_repeated_advantage` or `library_adequate`. Supply the same ordinary
  initial local probe and the actual deterministic results. Ordinary accepted
  rechecks keep their original updated site.
* A stable, non-adequate refit where `no_shared_rate_evidence` stopped the
  search. Pick the smallest mean omitted-design flexible-probe error among
  tested locations with positive distinct gain above 1e-12. Round scores at
  12 decimals as before, keeping the first on ties. Try the usual first
  library batch. Require a numerically stable completed screen with usable
  directions or a completed negative screen. Compare extra deterministic and
  proposed candidates to this common prefix and to the original references.
  This stratum changes the site decision as well as the request rule.
* No forcing on unsupported structures, unresolved numerical work, failed
  screens, already adequate initial/refitted equations, insufficient
  designs, or remaining loss within the adjustable coefficient space. These
  are outside the sensitivity comparison. Do not use labels to route.

For each offered site and profile use the same alias-only model evidence and
prompt, one draw of up to three strings. Count refusals, attempted requests,
usage, stop status, truncation, accepted operations, distinct nominations,
actual starts, numerical qualification, admission, selection and gains or
regressions. Include empty replies and rejected candidates in denominators.
Duplicate request bodies across separate experimental units are dependent.

### Panels, held separate

* **New transfer panel.** Eight new systems designed independently by Astra
  before any runs. Use only the released training packets for a fresh
  deterministic parent per task. Lock the complete decision roster before
  issuing schedule-only forecasts. Send the full prediction lock to Astra
  before any new target generation. All systems and all four schedules per
  system stay in the denominator. This is the primary transfer check.
* **Known graph.** The 12 artificial laws of the earlier shape study,
  same common equations, prepared points and six training events as before.
  Three new commands per law. This measures capability on a favorable
  graph previously examined by the team. The common graph and command
  designs make the 12 related.
* **Earlier construction.** Repeat the earlier eight synthetic construction
  controls from their authenticated selected parents, holding their initial
  scripted sketches fixed. Three new commands each. This tests the previous
  zero-invitation result on the same parents. No credit for generating a graph.
* **Public nine.** Reuse the deterministic parent in the training lock for
  the nine public tasks above. Training error and scientific checks only.

Report post-start MSE divided by fitting variance including starts, equal
target and event weights, then repetitions within each system, then systems.
Always show failures separately. A persistence fallback is failed coverage.
Include a raw score with that curve for comparability with the prior
artificial study, and report common valid support separately if needed.
Do not choose the better arm or model by system. Compare standard with its
library, broader with its library, and broader with standard. Inspect
incremental costs and material changes exceeding the larger of 0.0001 and
5 percent of the respective comparator NMSE, in either direction. Report
both individual requests and per-system means. A missed opportunity needs
a material forecast benefit over the broader deterministic control at a
site that standard would skip. A training gain alone cannot establish this.

Precommit the rosters, prompts and sites before collecting their shape
replies. Seal all candidate choices before scoring. Use the same fixed
policy in each panel and keep the results separate. These small panels
cannot establish an optimal threshold, unique mechanism or model ranking
outside the tested regime. Record any deviations before interpreting results.
