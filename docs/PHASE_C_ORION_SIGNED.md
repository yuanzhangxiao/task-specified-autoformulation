# Optional fitting for targets with an unspecified sign

December 19, 2026. This is a separate experimental route. The existing protected fitter still abstains on these contracts. A negative reading alone never activates this route.

## Scope

The public interpreter must supply a domain for each target. At least one domain must be exactly `unspecified`. Each other target must be `positive`, `nonnegative` or `unspecified`. This permits a sign change only on an explicitly unconstrained channel. A missing declaration, unknown domain, conflict, unsupported initial preparation or missing required contrast cannot be rescued by treating a channel as signed. Keep any pre-existing abstention unrelated to sign.

```python
from pathlib import Path
from scripts import orion_signed
from scripts.graph_release import pool, protected

def run(out, prompt, train, events):
    choice = orion_signed.fit_public(
        Path(out), prompt, train, parents=2, calls=1500, recovery=True,
        constructor=pool.generate, constructor_id=pool.constructor_id(),
    )
    model = choice["model"]
    if model is None:
        return {"route": "abstain", "reason": choice["reason"]}
    if not protected.review(model, train)["admissible"]:
        return {"route": "abstain", "reason": "effective graph failed public cuts"}
    signals = [orion_signed.inputs(row) for row in events]
    return {"route": choice["route"], "predictions": orion_signed.predict(model, signals)}
```

Pass only the fitting complement to the interpreter and the trusted constructor. The adapter accepts the same [public rows and constructor contract](PHASE_C_ORION_PROTECTED_FIT.md) as the protected API. Use a fresh output location for every distinct call. On resume the plan binds training rows, public text, budget, constructor identity, source digests and numerical environment. The trusted callback is responsible for deriving proposed defaults solely from its arguments. The route retains warnings. The prediction API accepts the schedule, measured covariates and auxiliaries, times and initial readings. It rejects subsequent target observations.

## What changes during optimization

* Pooled fitting checks each channel against its own sign contract. It still checks finite values, transfer stores and nonnegative contributions relative to declared offsets.
* During constrained feature fitting the solver omits only the level inequalities without a declared sign or offset. The residuals and derivatives use the same row mask. The objective still includes those channels. Per-event, per-target, rare-response, contrast and shape constraints remain in the optimization.
* The interval check keeps all measured minima. It discards only violations of an unasserted level constraint. It keeps contribution and storage violations. A separate denser initial-only replay checks the declared target bounds again on every issued trajectory. These are numerical checks with finite resolution.
* Two starts share a per-start allowance of 1,500 evaluations by default. Up to 1,000 go to pooled fitting. A finer protected feature fit can use the remaining 500 after pooled agreement. A numerically unresolved primary branch may continue once on a finer grid for up to 500 more per start. Both starts must terminate on their reported checkpoint, satisfy the active protections, and agree on the relevant losses within the existing ratio of 1.05 plus 1e-8. This checks reproducibility of the attained loss. It does not prove global optimality or coefficient uniqueness.
* A forecast needs replay agreement and the existing scientific and intervention checks. A repeated feature discrepancy is eligible for the existing warning only under its own evidence rule. A response shape mismatch blocks issuance. Among admissible parents, prefer ordinary admission, lower training NMSE, fewer fitted parameters and then earlier roster order. Check the effective graph again before releasing the choice. There is no second selection after that check.
* The optional route has a smaller search than the protected pipeline. It fits generated parents and allows one numerical continuation. It performs no equation revision, amplitude rescue or rare-pulse recovery. Its `choice.json` includes candidate receipts, work and final disposition. It has no separate joint decision or baseline export.

## Registered comparison

The source is an existing public panel plan. Registration checks the graph policy and all training assignments without reading old choices or performance. It selects fitting complements with explicitly unspecified domains from the interpreted public inputs, excluding specification conflicts. It records the complement IDs and domains before any fit. The worker then resolves each training subset from its registered IDs. The source directory is never modified.

```bash
export PYTHONPATH=src:.
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=output/orion-freeze-20261219/signed
prior=output/graph-freeze-20261219/protected
python -m scripts.orion_signed_panel register --source "$prior" --root "$root" "${dirs[@]}"
python -m scripts.orion_signed_panel worker --root "$root"
python -m scripts.orion_signed_panel lock --root "$root"
python -m scripts.orion_signed_panel score --root "$root"
```

Use the same public packet directory array `dirs` as in the source registration. Multiple single-core workers may share this root. Rerun workers after interruption. Finish all workers before the lock. Omitted outcomes are scored only after every export or abstention has been sealed. The per-packet summary reports coverage, warnings and the error of issued forecasts separately. A panel pass requires an all-training model, every omitted event forecast and mean omitted-event NMSE at most 0.10. Counts are per event. A missing forecast is never a zero loss. Search calls include retries. Sensitivity calls are separate. Elapsed time includes construction and audit work, and the sum over fits may exceed elapsed wall time with parallel workers.
