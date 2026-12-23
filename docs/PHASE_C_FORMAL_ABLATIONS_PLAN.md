# Controlled comparisons of the frozen formal method

23 December 2026 · [Primary registration](PHASE_C_FORMAL_FREEZE.md) ·
[Comparison identities](../configs/phase_c_ablations_v1.json)

We fixed the six questions before the primary validation run. This document
specifies how to implement them after seeing the primary validation summary.
These are development comparisons. The primary method, input interpretation,
coefficients, validation requests, metrics and fallback order remain frozen.
No test partition enters this work.

## Comparisons on the same 28 presentations

All policies inherit exactly the same constructed model, its numerical
fallbacks and the same training-only input mapping. Each returns one
recommendation before receiving any validation schedule. Keep results for
every presentation, even if the opportunity for a particular change is absent.

1. **Parent.** Use the input to post-construction revision. The parent
   already incorporates the earlier construction search and fitting.
   Additional checkpoints show the first eight refits and the final
   feature-preserving choice after two equation rounds. To isolate graph
   editing, retain successful focused refits but stop before a new route is
   tried. The four stops measure different amounts of work.
2. **Fixed structure.** Allocate up to 18 local coefficient slots in groups
   of 2, 3, 3, 3, 3, 2 and 2, then up to two focused response refits.
   Preserve the starts, duplicate exclusions, acceptance and stopping
   conditions wherever applicable. This matches the 20-slot ceiling.
3. **Remove feature retention.** Remove the individual shape veto at
   promotion, simplification and response recovery. Continue measuring the
   features. Keep the objective, placement, repeated signed error checks,
   structural, numerical, domain and intervention checks in force.
4. **One extra pass.** Starting with the primary choice, permit one more
   attempt at recurrent shape errors present in two or more training
   events. Permit three slots per eligible group, starting with a refit.
   Require a proposed structural improvement to survive removing the event
   with the largest gain, on both grids. Stop after at most one accepted
   revision. Account for the incremental budget separately.
5. **Operation source.** At a given expansion decision compare the original
   deterministic library, three GPT-OSS-20B suggestions alone, and their
   union. Swap one round at a time. For an early swap, repeat the downstream
   deterministic round and response policy on the new incumbent. For a
   late swap, share the entire preceding search. This measures two
   interventions on the frozen procedure. It does not measure an adaptive
   policy that calls the proposer at every step.

   Reconstruct every available location, training residual and argument pair
   on the frozen path before requesting any suggestions. Report the subset
   where the earlier request trigger fires as well. The prompt asks for
   new operations and lists the initial vocabulary. This tests adding
   mathematics to the existing system. It gives the language model no
   access to public names, test or validation inputs or target histories.
   Freeze one response per unique serialized request, seed 100, temperature
   0.2, 3,584 generated tokens at most. Never resample a bad reply.
   Apply the same parser, domain checks, argument search and nonlinear
   optimizer in all arms. A suggestion repeating a library operation is
   available to the proposer-only arm and counted once in the union.
   Assign a shared edit to the same solver slot where possible. Leave
   unused slots empty if the menu contains fewer than three admissible,
   distinct operations. Missing transport receipts prevent comparison.
   Log failed responses separately from mathematical rejections.

The four stages of post-construction work allow 8 coefficient, 6 expansion,
2 focused and 4 graph slots in the primary. Each slot in every policy
allows 36 evaluations and 3 checkpoint audits. Report calls actually used,
including unsuccessful attempts, and charge previously computed identical
work to every policy using it. The cost of generating and screening
expressions is additional. Equal limits do not imply equal elapsed time.

## Early exclusions as a separate computation experiment

The graph constructor first merges its two initial seeds and width-24
menu by exact identity. Reconstruct that finite menu and its repair
records from the same compiled training inputs. Include every declared
candidate in this menu, before repair and before limiting the shortlist
to two. Report newly generated repairs and deployment choices separately.

Compare applying necessary graph conditions and the structural training
error bound before a numerical fit with postponing them until after the
same fit. Check reachability independently by forward traversal. The
public clauses and the training contrast clauses have distinct meanings.
An observation gap larger than twice the allowance excludes a common
prediction only **under that allowance**, shared initialization and equal
external histories on the corresponding paths. The allowance of 0.01
training standard deviations in the constructor is a sensitivity setting.
It is neither an estimate of measurement noise nor an accuracy guarantee.

To exhaust the menu, use one deterministic start at the supplied formula,
up to 36 residual evaluations, the existing domain-aware fit and replay on
the two integration grids. Use the same declared-graph checks, common
numerical replay and effective fitted graph checks for both orders.
Compare identities of admissible fits and best replay loss, including ties
and empty sets. This measures the savings of filtering before the same
bounded fitting task. It cannot estimate the wall time saved in the entire
primary pipeline, which admits at most two parents to its costlier fitting
stage and also has other mathematical routes. Keep unsupported routes in
the roster. Alternate the order of measurement across the panel. Include
screening and verification time. Record any results unresolved by the
solver.

## Scoring and interpretation

Use independently sealed archives, resource accounts and training replays
before the comparison forecasts. Issue all validation forecasts before
scoring any new outcome. Compare training and validation using the
[original scoring definitions](PHASE_C_FORMAL_FREEZE.md#registered-evaluation).
Use an equal-weight presentation mean and show the secondary means by
distinct training panel and by event. A material difference exceeds the
larger of 0.0001 and 5% of the smaller NMSE, following the
[earlier comparison](PHASE_C_COUPLED_REVISION_PLAN.md). Also show raw
differences, feature transitions, responses, complexity and worst events.
Condition only on opportunities defined before the comparison, never on
successful applications. No cross-presentation winner selection, repeated
sampling until success, or inference treating aliases as independent.
