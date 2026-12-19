# Parent breadth under a fixed solver budget

The [complete five-task comparison](PHASE_C_BREADTH_PANEL.md) uses this search on all 25 fitting subsets, locks the decisions and evaluates omitted training events separately.

This is a training-only comparison for [Astra’s December 18 request](../work/agent-comms/2026-12-18-astra-parent-breadth.md). It leaves all previous forecasts, routing decisions and advice intact. An eligible parent here is a candidate for later comparison. The script cannot release a forecast, request a model change or open a validation or test file.

## Can we widen the search safely?

The [pool audit](../output/orion-parent-breadth-20261218/pool-smoke/summary.json) rebuilt 24 distinct structures in each of 25 fitting subsets, including the full training set and four separate complements for each task. The two original proposals matched all 42 archived records in the 21 subsets where the guarded rehearsal had a roster. The other four subsets were blocked before fitting. On each T2 task the second omitted group leaves no matched control and the third removes the informative administration. The breadth search preserved these abstentions.

| Full training task | Distinct structures | Distinct graphs | Ready as proposed | Repair available |
|---|---:|---:|---:|---:|
| T2 easy | 24 | 18 | 11 | 13 |
| T2 hard | 24 | 23 | 24 | 0 |
| CSTR easy | 24 | 17 | 23 | 1 |
| CSTR hard | 24 | 14 | 24 | 0 |
| Coupled basins | 24 | 1 | 24 | 0 |

Counting within fitting subsets, 462 parents can enter unchanged, 42 have an admissible repair and 96 belong to blocked subsets. Distinct structures compare graph and formula records with starting coefficients removed. Graph counts describe the representations as serialized. In the basin task all 24 structures shared one graph. A structure count by itself can overstate diversity. A separate [T2-easy fold 3 launch](../output/orion-parent-breadth-20261218/matched/t2-easy/fold-3/summary.json) spent zero optimizer calls in all four arms because the required input had no variation.

**Parent breadth and repair breadth are separate.** After fixing the pool, a comparison with the [historical training audit](../output/compensation-rehearsal-20261217/breadth/summary.json) found all four successful original T2-easy parents. Historical IDs 16, 7, 15 and 19 are at positions 21, 3, 14 and 23. All receive a direct repair in this first-legal-edit comparison. The earlier selected repairs included both a direct and a filtered term. This experiment can test survival of the parent but cannot establish whether those earlier repaired equations are recovered. Compare a broader repair menu at the same total budget before drawing conclusions on T2. Historical scores and choices were excluded from generation and selection.

## Procedure

1. Regenerate the original two proposals alongside the wider construction. Preserve their actual identities, including a tentative edit that moves when the generation limit changes. Deduplicate structures within the subset. Fill the remaining slots with priority for a repairable parent and previously unrepresented graphs. Record any shortfall.
2. Use the current training subset to check public obligations and inferred dependencies. A forbidden input or an excluding pooled error bound disqualifies that graph. A pointwise conflict alone does not. Where a required path is absent, admit at most the first legal edit from the existing input-repair menu after structural checks. Unsupported repairs stay pending. Every solver call on a repaired graph counts toward its arm.
3. Use prefixes of this single pool. Give each viable branch a pooled fit from the declared first start, with a cap of the total budget divided by 96 and rounded down. Rank the independent numerical replay. Protect the original pair in the first reduction. Reserve a repair route and a structurally diverse slot selected by deterministic hash when space allows. Give survivors a second probe from an independent start with twice the first allowance. Both reductions record why each branch advanced. An unresolved probe can survive.
4. Refine 2, 3, 4 and 4 finalists respectively from rosters of 2, 6, 12 and 24. Their intermediate rosters contain up to 2, 4, 6 and 8 branches. Split the remaining allowance before observing fit results. Each finalist starts fresh with the guarded two-start fitter and a reserved quarter for a bounded recovery on both starts. Odd remainders, early stops and unused retries stay unspent. Report actual calls and separate sensitivity work. Reused computation is charged once to every arm that depends on it.
5. Require original terminal agreement, mechanism and signed input checks, active required pathways, individual losses, dense domain checks and initial-only replay. Compare protected and recovered fits against their own pooled references and prior retained fit when available. Check the paired waveform, each output’s own observed extrema and fitted amplitudes, the focal peak and response phases. Rank only eligible fits by training NMSE, then parameter count and stable ID. A recurring-feature warning is retained for review. This diagnostic does not use the alternative forecast-with-warning policy. No result here authorizes replacing an earlier model. Original automatic routing remains available in each deep-fit record.
6. Use an optional control on the six-parent roster. Deep-fit every remaining viable parent at exactly the same finalist allowance and starts. Exclude this extra cost and all extra results from the matched search. Report whether the progressive search retained the eligible exhaustive winner. If none qualified, that question is unanswered.

## Small matched controls

The [CSTR-easy run](../output/orion-parent-breadth-20261218/matched/cstr-easy/full/summary.json) used all 16 training events and the same ceiling of 2,400 solver evaluations per arm. Each width retained the repaired first parent with a direct jacket-feed temperature input. Its finer-grid training temperature NMSE was **9.40 × 10⁻⁸** in every arm. The structural edit supplied a required input before optimization. Its fitted coefficient was −2.65 × 10⁻⁵. Holding the jacket-feed input at its initial value while keeping the measured jacket temperature and all other signals unchanged moved reactor temperature by at most 9.07 × 10⁻⁵ K. That small conditional response clears numerical resolution. It cannot establish the total physical effect through the measured jacket temperature.

| Parents | Search calls | Of which retries | Sensitivity calls | Eligible finalists | Fitting seconds |
|---:|---:|---:|---:|---:|---:|
| 2 | 947 | 188 | 192 | 1 of 2 | 8.7 |
| 6 | 1,365 | 257 | 304 | 1 of 3 | 18.3 |
| 12 | 1,725 | 270 | 512 | 1 of 4 | 37.8 |
| 24 | 1,639 | 133 | 402 | 1 of 4 | 30.9 |

Timing sums measured work per arm on the local machine, excluding shared pool generation (4.3 seconds) and the exhaustive control. The repaired branch cost 120 calls in each arm. The exhaustive control added 1,487 solver evaluations. Of the six deep fits, only that same parent qualified and the other five remained numerically unresolved. The search retained the winner in this example. Neither a universal screening guarantee nor a benefit from widening the pool follows.

In the [CSTR-hard control](../output/orion-parent-breadth-20261218/matched/cstr-hard/full/summary.json) all four widths abstained, using 1,692, 1,549, 2,355 and 2,400 search calls. Width 2 left one recurring-feature warning and one numerically unresolved candidate. At widths 12 and 24 all four finalists remained numerically unresolved. The lowest descriptive training NMSE (about 0.00655) therefore supplies no basis for changing their equations. A separate exhaustive six-parent check consumed another 1,442 solver evaluations and also admitted no fit. Four required further numerical recovery, one returned a recurring-feature warning, and one was routed to a revision comparison with an unchanged-equation refit. Reporting a retained-winner rate for this case would be misleading. A numerical stop alone supplies no evidence that the equations are inadequate.

The [coupled basin control](../output/orion-parent-breadth-20261218/recheck/basin/full/summary.json) used six training events. Widths 2 and 6 retained p01 at 8.23836 × 10⁻⁶ NMSE. Widths 12 and 24 retained p07 at 8.09183 × 10⁻⁶, a 1.78% relative improvement. The four searches spent 128, 295, 489 and 759 solver calls. The exhaustive six-way control also chose p01, at 196 extra calls. These results concern in-sample selection. All 24 basin candidates share the same graph and differ in their equations.

## Source identity

The initial pool audit and CSTR studies pinned the Python library tree at source digest 82f22ee4. The addition of separate sensitivity modules changed this digest during the CSTR-hard run. The [CSTR-easy rerun](../output/orion-parent-breadth-20261218/recheck/cstr-easy/full/summary.json) and [CSTR-hard rerun](../output/orion-parent-breadth-20261218/recheck/cstr-hard/full/summary.json) at digest 1b79952b reproduced all four arm summaries exactly for each task. The table reports timings of the initial run.

## Running the study

Run from the project checkout with the training packets installed. Keep the source and policy fixed for deterministic resume. A new directory is required after a source or budget change. The optional pool audit needs the archived protected rehearsal. The fitting launcher generates its own pool directly from public training inputs.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=output/parent-breadth-reproduction

.venv/bin/python -m scripts.parent_breadth_pool \
  --root "$root/pools" --source output/protected-rehearsal-20261217/joint

.venv/bin/python -m scripts.run_parent_breadth \
  --root "$root/matched" --task cstr-easy --budget 2400 --control
```

For the larger prospective comparison, choose one task and subset per CPU job. A complete sequential equivalent follows. Each subset uses its own pool, sealed solver receipts and decision. The four complements never score their omitted events.

```bash
for task in t2-easy t2-hard cstr-easy cstr-hard basin
do
  for subset in full fold-0 fold-1 fold-2 fold-3
  do
    .venv/bin/python -m scripts.run_parent_breadth \
      --root "$root/budget-8000" --task "$task" --subset "$subset" --budget 8000 || exit 1
  done
done
```

Read `summary.json` for candidate identities, nested survival, eligibility, replay errors, actual work and retry counts. Read `elapsed.json` separately for machine timings. Eligibility coverage denotes the presence of a fully admitted fit within a subset. Measuring forecast coverage and the performance of omitted events requires a separate locked audit.
