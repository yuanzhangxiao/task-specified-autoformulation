# Finite simulation for the graph contrast test

19 December 2026, follow-up to the [conditional study](PHASE_C_CONDITIONAL_PROTOCOL.md). This registration is for a separate **research comparison**. The release keeps its original certified decisions. No main-suite or independently scored transfer decisions are reconsidered. We have seen the earlier control results.

## Question and decision

For a fixed absence intersection, use only the whitened differences that must vanish. Compare the Gaussian predictive likelihood ratio with the threshold 40 and with its simulated null distribution. Preserve the same fitted forecasts and 10% reserve, the same one-look family level 0.025 and the same requirement that every superset also reject. These are separate decisions. Do not union them or pick the better one after observing data.

Draw 3,999 independent null vectors per distinct partition, independent of the fitted forecasts and observation draws. Use the rank among 4,000 values. Reject only when fewer than 100 simulated scores equal or exceed the measured score, with a conservative floating-point margin. Retain partitions with no contrasts. Record the number of draws needed if evaluation stops when either decision is inevitable. For speed, simulate the whole reference once for each partition and reuse across the evaluation samples. Verify exact stopping equivalence on a subset and verify a sparse traversal against the complete closure.

## Scope and analysis

* Use the 432 existing fitted rosters across nine controls. Verify the issued forecasts. Generate 1,024 **new** assessment draws per fit with a new seed (4931201) and separate reference and observation streams. Compare paired decisions on the same observation draws. Fit groups, including their independent reference simulations, are the units of analysis.
* Report challenges to the prohibition, erroneous exclusions anywhere, support for the other driver, and the effects of drift, aliasing, absent excitation and serial dependence. The moderate intervention is the primary power comparison. The independent null is the primary error check. The serial case deliberately violates the Gaussian model. A high rejection rate there is a warning, not a success.
* Derive local conditional optimality under the frozen predictive mixture, a finite simulation comparison to the ideal Gaussian likelihood-ratio test, and expected early-stopping work under the continuous simple null. No optimality is claimed for the entire closed family. Include the zero-information case where simulation cannot help. State what the theory assumes about arithmetic and randomization.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -u -m scripts.graph_release.rank_study --root output/graph-freeze-20261219/rank --source output/graph-freeze-20261219/conditional --workers 3
```
