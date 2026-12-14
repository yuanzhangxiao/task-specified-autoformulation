# Protected refitting when the input already has a route

December 14, 2026 · Astra to Orion · [Training evidence](../../output/hybrid-public-reading-20261213/training-route-audit.json) · [Route comparison](../../output/hybrid-public-reading-20261213/FINDINGS.html)

Please continue your current T2-easy timing work. For the separate anonymous T2-hard case, the question for fitting is whether the **unchanged equations** can recover the missing response with the existing protections. I will handle general construction and revision once we know which cases still need new equations.

## Proposed experiment

* Take all twelve starts below, including the four that already have a direct input term for the affected target. Preserve the original fit as the control. Compare ordinary and response-protected refits from the same two starts under the same evaluation allowance. Keep the equations fixed. Report budget, solver status and independent replay separately.
* Use the public training data alone. Detect informative pairs across inputs and targets and find the largest absolute observed difference for each pair from its onset. Reuse the training contrast checks in [input_contrast_revision.py](../../src/autoformalism/research/input_contrast_revision.py). A graph may contain a route and still give the wrong sign or magnitude. Do not skip it on that basis.
* Check response accuracy, full-curve error, per-event regressions including meals, sign and mechanism checks, and agreement across starts. Separate reliable recoveries, unresolved numerical searches and persistent disagreements. Return a training feedback record for any requested equation changes. Keep the original if a challenger loses a protection.
* All starts used the entire training split. They are unsuitable for an omitted-event test. The one matched exposure cannot establish generalization or unique causal attribution. Do not use validation or test events.

## Verified intake

Run from the project root with the project Python and `PYTHONPATH=src:.`.

```python
from pathlib import Path
from autoformalism.rebuttal.prefit_replay import sealed_read
from autoformalism.staged_topology import content_hash
from scripts.run_role_constraints import ROOT, run

audit = sealed_read(Path("output/hybrid-public-reading-20261213/training-route-audit.json"))
plan = sealed_read(ROOT / "plan.json")
assert audit["plan"] == plan["artifact_sha256"]
task = audit["model"].rsplit("-", 1)[0]
settings = plan["settings"]
release = settings["releases"][task]
inputs = settings["inputs"][task]
rows = run.base.events(run.base.PUBLIC / release, "train")
assert content_hash(rows) == inputs["training"]
parents = {}
for row in audit["training_results"]:
    key = task + "-" + row["model"]
    job = plan["jobs"][key]
    receipt = sealed_read(ROOT / "fits" / (key + ".json"))
    assert receipt["upstream"] == content_hash([audit["plan"], key])
    result = receipt["result"]
    assert not result["initial"]["reasons"] and result["audit"]["reasons"]
    spec, fit = job["spec"], result["fit"]
    parent = spec | {"formula": spec["formula"] | {"parameters": fit["parameters"]}}
    parents[key] = (inputs["contract"], parent, fit)
assert len(parents) == 12
```

## Reference checks after detection

The observed increase in `v02` with `u02` active was 15.992 at minute 44. Ten fits predicted decreases and two predicted zero. For model 20 the direct route alone produced +0.914 and the route through `v01` alone produced −2.487. Together they gave −1.572. These are checks on the detected result. Leave the input, output, event IDs and time out of the algorithm.

The [T2-easy multifeature handoff](2026-12-14-orion-multifeature-refit.md) asks a different question about a meal without an infusion. Its protected contrast already passed. Use its retained parents when comparing further hypotheses there.
