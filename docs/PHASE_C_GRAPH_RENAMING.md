# Change only the notation and run the constructor again

20 December 2026 · Reproducibility check on the eight public development packets

The original named and anonymous tasks sometimes differ in the actual
requirements and descriptions. An agreement or difference between them
need not be explained by variable naming. To isolate this question,
make one reversible change of notation in memory. Never edit a benchmark.
Run the complete training workflow on the resulting copy.

* Take all declared target, auxiliary, input and covariate tokens. Give
  them neutral identifiers whose lexical order is the **reverse** of the
  original order. Use a simultaneous whole-token substitution in the
  supplied prose, including any explicit pathways. Check exact recovery of
  the original wording by inversion. Keep declaration order, observations,
  time, input interpolation, event identifiers and the units fixed.
* Use a neutral numerical directory for each copy. Fit from the altered
  prose and training rows alone with the [same general
  rules](PHASE_C_SHARED_GRAPH_CHOICE.md). Lock all choices. The training
  program never takes the original fitted model as input.
* Translate input-only requests, reverse the output mapping after rollout
  and check every sample of every full-training curve against the original
  [primary comparison](PHASE_C_SHARED_GRAPH_RESULTS.md). Report the maximum
  absolute discrepancy in units of the target's training standard deviation
  and changes in which procedure supplied the curve. Include the earlier
  method and the new alternatives separately.

Use the eight public training directories as positional arguments.
Keep unmodified receipts at `$STUDY/joint`. The second command needs no
original model optimization. Repeating the commands verifies their records.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.graph_rename.fit --root "$STUDY/relabel" --workers 4 "$@"
python -m scripts.graph_rename.compare --root "$STUDY/relabel" \
    --previous "$STUDY/joint" --out "$STUDY/relabel-compare" --workers 4 "$@"
```

This is an invariance test within one design. It cannot establish semantic
equivalence across arbitrary paraphrases, robustness to noise, transfer to
other systems or accuracy on events outside fitting.

## What changed

Both runs gave the same sealed training and comparison records on resume.
These are full fitting-set forecasts. `Same` counts events whose selected
method was unchanged. Differences are maxima over samples, targets and
events after undoing the relabeling.

| Public description | Same | Largest difference in training standard deviations |
| --- | ---: | ---: |
| Anonymous reactor, easy | 16/16 | 0 |
| Anonymous reactor, hard | 16/16 | 0 |
| Device, hard | 16/16 | 0 |
| Anonymous device, hard | 16/16 | 0 |
| Anonymous T2, hard | 16/16 | 2.86e-14 |
| Anonymous T2, perturbed, hard | 16/16 | 1.45e-14 |
| Named T2, hard | 0/16 | 1.534 |
| Named T2, perturbed, hard | 0/16 | 1.805 |

The named source clause refers to meal timing and amount. Its input
description mentions carbohydrate ingestion. The original parser used
the word `meal` in an input identifier to make that connection. After
substitution the interpretation was unresolved. The constructor then
issued a numerical input-response reference for each request. All 32
trajectories exist, even though the mechanistic proposal was absent.

There is also an effect on earlier models that the last choice can hide.
For anonymous T2 the earlier numerical procedure differed by up to .820
and .856 standard deviations, and the intermediate procedure by up to
.827 and .154, respectively. The selected compact model was stable on
both. This is evidence of stability in some final decisions, **not** an
invariance theorem.

* Training receipt `ac40292c742fdbc9fa5bdf82daf497db4d3e7c908031d179c86e984b006b6140`
* Comparison `46a9b1c780bf86636ad0ff17826a747a7d82118030e71a81a762133096ee40b9`
