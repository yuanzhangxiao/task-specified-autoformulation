# Graph search and protected fitting protocol

Registered 19 December 2026 before the new fitting panel. Research software freeze, training only. No official validation or test access. Previous experiments used these training events. This is a reproducibility and transfer rehearsal on the existing suite.

## Decisions fixed before the run

* For every public packet in the common development release use the prompt and training events only. Include unresolved prompts. Make five independent decisions per packet, one for the complete training set and four for disjoint omissions assigned by hashing identifiers with the same split as [Orion's comparison](PHASE_C_ORION_PROTECTED_FIT.md). The model constructor receives no packet identifier. An omitted training event is excluded from interpretation, thresholds, graphs, starts, recovery and selection for its fold.
* Use the existing public language reader and its checks on causal preparation, directions, domains, required inputs and availability of schedule contrasts. An unsupported compulsory reading or missing essential comparison warrants an explicit abstention. Retain balance and pathway requirements. Use training differences above twice 1% of each target's pooled fitting standard deviation as a **sensitivity setting** for graph construction. This is a chosen pointwise error tolerance, without a measurement-noise interpretation or statistical confidence level.
* Build the two original proposals and the broader roster of up to 24, removing duplicate hashes. Require both public paths and all informative pair disjunctions. Repair each of the first two deficient proposals by searching additions to a fixed equation graph, excluding balance rewrites. Permit direct or filtered drives, links between differential targets and, for shared causal initial maps, a decaying memory of an observed initial target. A direct term costs one. A new memory costs three including its two coefficients and one new state. Use cost at most four, at most 1,024 expanded nodes and at most four inclusion-minimal solutions per search. Recheck the realized graph and public obligations. Give each primary slot one qualifying original or its first admissible repair, preferring a distinct explanation on the next repair. Fill remaining empty slots from the larger screen and extra repairs in deterministic order. Fit at most two. A limited search cannot prove impossibility outside this menu.
* Apply Orion's guarded joint fitting with 1,500 calls per primary start, one ordinary revision round, protected confirmation and the fixed conditional recovery policy. Preserve every warning, failure and abstention. Recheck graph reachability at the final parameters using dependency simplification. Discard an export if a required structural cut fails. This graph check cannot certify effect size or identify physiology.
* Require one sealed disposition per fit before scoring. Report full-training exports, warning counts, coverage, rollout failures, mean and worst issued NMSE after the initial sample using fold fitting scales. Abstentions never count as zero error. The inherited development target requires complete coverage, a full-training model and mean NMSE at most 0.10. Report per-target failures separately. On the five shared cases, compare like-for-like omitted events to the protected procedure without the new graph policy. The primary fitting allowance is equal. Screening work and conditional extra calls can differ. Do not substitute a better comparator into the frozen policy after seeing results.
* Do not interpret counts across renamed or perturbed variants as independent experiments. Separate independent synthetic transfer tests and controlled statistical calibration from this panel. The latter use known simulated noise. The posterior must never serve as a second likelihood on the same observations.

## Run the public panel

From the checkout with the project environment activated, use the same root and input list for resume. Only the worker count may change.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python -m scripts.graph_release.panel --workers 3 \
  --root output/graph-freeze-20261219/protected \
  artifacts/phase-c-development-final-v2/public/phase_c_*
```
