# Frozen verification-guided revision

28 December 2026 · [Discovery interface](PHASE_C_DISCOVERY_INTERFACE.md) · [Method and development results](PHASE_C_MECHANISM_INTEGRATION.md)

The annotated tag `phase-c-verification-revision-v1` points to commit `a5be392b7091e5085a3edffb306f7fe86df84d59`, tree `43e9d45afb9e93f18ca2537e293d532f91f48c26`. This preserves the tested code, including the [trigger and budget](../scripts/verification_feedback/revise.py), [guard](../scripts/model_discovery/protect.py), solver, grammar, [entry point](../scripts/model_discovery/pipeline.py) and [study runner](../scripts/mechanism_integration/reproduce.sh). The earlier forecasting releases retain their original identities and evaluations.

## Decisions covered

* Use `python scripts/run_experiment.py discover fit` with the default fixed ordering (`--order static`). Start from the public packet and cited reading. The hybrid condition uses the four sealed graph invitations and the algorithm-only control omits them. A new task supplies its own reading. Neither a supplied interpretation nor a cached sketch counts as an independently verified physical fact.
* Keep the admission rules, construction limits and 108 objective calls per start. Check the selected fit using the existing numerical refinements. Reopen an actionable shortfall once. Propose two batches of up to five structures, each with two starts. Preserve binding findings, forbid new conflicts and retain the numerical band with relative slack 0.05 and absolute floor 0.0001. Retain the previous pool and report outside-band scientific alternatives separately. The adaptive edit ordering and equal-start refits are controls.
* Lock the serving equations, parameters and every selection before any additional physical measurement. Never let an additional sensor, a later interpretation of the sensor or the assessment outcome choose a different forecast. An interpretation left open by the frozen reading stays open in that record.

## Reference checks

The checked development replay used Python 3.12.16, NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3, Pydantic 2.12.5 and CasADi 3.7.2. The [replay script](../scripts/mechanism_integration/reproduce.sh) fixes numerical threading. Exact byte agreement is a check on this environment.

| Artifact under the replay directory | Record digest |
|---|---|
| `entry/manifest.json` | `20773b0ae9adf62c7bfd71e83a058edb970e6591c2eda44a17f18881df3d4f3b` |
| `training/lock.json` | `43a937157f05591bfbeaa2defe2b193a8cc79f07441c663ba6ca8a2ef4966f7c` |
| `physical/interpretations.json` | `b175ee819c13ccbd6a967d973fb6e3f7e3288bc8673b78e94de7fed0d26c5f06` |
| `physical/manifest.json` | `dc52b87e35706a1526299ea0f16506eb39316ec71f3ef09ca2577d030b23c26f` |
| `anonymized/manifest.json` | `42e9bc853bf3b90cb4d4db5ad9548aec33caaf1bd0642bef7b1f81671363e12a` |

All 18 decisions matched the training lock. Four of nine systems per mode used 20 extra starts. Five per mode stopped without new fits. The interpretation and measurement commitments identify a subsequent assessment of that roster. They supply no evidence for choosing a forecast. These familiar nine systems are development data. A freeze at this point cannot turn prior exploratory use into a prospective experiment.

Verify the tag from a checkout without modifying the working directory.

```bash
git rev-parse 'phase-c-verification-revision-v1^{commit}'
git rev-parse 'phase-c-verification-revision-v1^{tree}'
```

The fixed defaults accept dense, clean, driven tasks with one or two targets, a common hidden preparation and expressible typed claims. A newer assessment may add evidence to the record downstream. A change to the revision decisions requires a different version.
