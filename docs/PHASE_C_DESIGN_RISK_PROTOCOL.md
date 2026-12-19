# Prospective computational check of Bayesian design risk

19 December 2026. This simulation reuses the A-only ODE forecast rosters and exact designs in the [conditional study](PHASE_C_CONDITIONAL_PROTOCOL.md). It is a **secondary controlled simulation**. The design and outcome models of that study have already been examined. Forecast scores, real benchmark decisions and registered significance tests remain locked.

**Question.** Suppose we can observe one complete event out of the 12 known schedules, to estimate whether the ban on input `u` holds. Can we choose an informative event using the proposed equations before reading a response? Restrict this experiment to banks with active and absent pathways both represented. Count all other banks explicitly. No active data acquisition is assumed in the main pipeline. The simulation diagnoses the value of a finite observation budget.

1. For each of the 432 existing fits, verify the pre-issued forecasts. Allow the decision routine to see only 12 design-specific sets of whitened means, the prespecified cost prior and the graph label of each component. Use all named point components including persistence and no reserve for this conditional design objective.
2. For each design bound the Bayes Brier loss by coupling pairs of models and integrating their one-dimensional Gaussian overlaps. Choose the least upper bound. If its possible regret exceeds 0.01, tighten using independent draws from that fitted predictive mixture, with simultaneous Monte Carlo error probability 0.01 **per roster**. Spend up to 16,384 draws per design. Drop designs whose lower bound exceeds the smallest upper bound. Report the gap, work, and failures of numerical interval intersection. Compare with the arithmetic mean over the 12 options (uniform random choice) and using all 12 events. No design uses system IDs or outcome labels.
3. Evaluate with a new random stream. Separately report conditional Bayes risk on 4,096 draws per roster from the fitted mixture and Brier loss on 1,024 new draws from the physical scenario of the first study. Neither evaluation enters the design choice. Examine shared model discrepancy, serial dependence, unidentifiable and missing-side cases. The finite-design guarantee applies only to the predictive mixture. Do not interpret performance under its own assumed distribution as validation against nature.
4. Average over the fitted rosters and report variation across fits. Overlapping designs use common evaluation draws. The procedure is a research diagnostic and does not replace the simultaneous graph review or the reporting rule. No official benchmark data.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -u -m scripts.graph_release.design_study --root output/graph-freeze-20261219/design --source output/graph-freeze-20261219/conditional --workers 3
```
