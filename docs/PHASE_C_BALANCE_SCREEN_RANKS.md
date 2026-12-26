# Training screen before coverage scores

The [plan](PHASE_C_BALANCE_SCREEN_PLAN.md) preceded this ranking. We reproduced the training ranking seal twice before joining any new fits. Only one of nine tasks supplied eligible algebraic observation roles. It supplied 7,778 constant-input intervals and 1,822 changing intervals. The flat control fixes one stationary level.

| Ranking | First three choices by original position |
|---|---|
| Original, one per link | 1, 2, 3 |
| Pooled, no quota | 1, 4, 5 |
| Separate increment blocks, no quota | 1, 7, 10 |

Ten forms tied for the smallest worst relative squared error, 0.0671267, in the last ranking. Five input transformations combined with either linear or mixed feedback gave the same error on held intervals. It dominated their errors on the changing intervals. The tie rule in the plan determines which of them fit the three slots. No model was fit by this screening diagnostic.

The immutable manifest in `output/process-evidence-20261226/ranking/manifest.json` has seal `52a57d7b462870e2bdb3e5af421ee065ff7bb565e90cddda7d0642cefee5e74e`. It includes one pinned record for every training packet, including the eight with no slots. The records contain the rankings, grid work, individual errors, structure identifiers and hashes of the two original starting points.

```sh
export PYTHONPATH="$PWD/src:$PWD" PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sd=output/process-evidence-20261226
.venv/bin/python -m scripts.process_evidence.separate output "$sd" "$sd/ranking" cd51ce756356ce38885cf87d705a35292ee5807a071157a2b70e57b199d5fd8c fdcbc8cfcce0266dcacf7d76cea96da339ec92beb5c2a499feb7357ea0d3cefd
```
