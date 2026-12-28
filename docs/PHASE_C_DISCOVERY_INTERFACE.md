# Run a public discovery task

For the method, results and limits see [construction with scientific verification](PHASE_C_MECHANISM_INTEGRATION.md). The `discover` command is opt-in. Its default path builds the pool, checks the fitted equations, revises when appropriate and records physical hypotheses. Controls and extra observations are optional. The default path is offline. See [hosted model settings and the optional feedback loop](PHASE_C_DISCOVERY_LLM.md) for `--model`, `--reply`, `--llm-feedback` and explicit `--live` access.

For a first run, the [two-instrument example](PHASE_C_COORDINATE_AMBIGUITY.md) generates all necessary inputs on a clean checkout.

## Inputs for one task

From the project root, activate the project Python environment. Run `python scripts/run_experiment.py discover -h` for the commands. Use a separate output directory per task, request and policy. Supply only the following two inputs for fitting.

* A directory containing exactly `task.json`, `observation.json`, `proposer_prompt.txt` and `train.json` in the [public packet format](../scripts/independent_verifier/training.py). These identify the public channel roles, schedule convention, preparation, observation law and measured training events. This version accepts dense clean driven tasks with one or two targets and common hidden preparation. Tasks must fit the supported graph and observation grammar.
* A request JSON file **outside** the packet. It has exactly five fields. `version` is 1 and `packet` is the directory name. `reading` binds quoted prompt lines to [typed claims](../scripts/flow_verifier/language.py) and preserves every remaining obligation. `limits` lists any public quantitative requirements, empty in this comparison. `sketches` is either empty or the four cached graph records with seed, public question digest and answer. The [loader](../scripts/model_discovery/inputs.py) reconstructs the questions, checks the digests and parses the replies. No prompts, validation outcomes or fitted parents can be added as extra fields.

This is an example from the nutrient study, showing the information in the public reading. The quoted line and role names come from this example only. A different task must supply its own cited reading. The algorithm does not translate unrestricted prose here.

```json
{
  "version": 1,
  "packet": "packet_52ca5ef9cff2925b",
  "reading": {
    "L5": {
      "quote": "a respiration pathway through which nutrient consumption depends on an oxygen level that evolves over time and is depleted by that consumption.",
      "claims": [
        {"kind": "common_loss", "source": "y1", "target": "y1", "actor": "internal", "role": "required"}
      ],
      "explanation": "The respiration rate depends on an evolving participant. The same consumption process depletes nutrient and that participant. This does not specify a response of oxygen to changes in nutrient level.",
      "remaining": ["The second stock in the common process must represent oxygen. Common depletion alone leaves its material identity open."],
      "size": "none"
    }
  },
  "limits": [],
  "sketches": []
}
```

## Fit and issue a forecast

For example, in a checkout with the staged development inputs, run the following commands. A new run requires only the corresponding public packet and request. `jq` in these examples extracts identifiers from the returned JSON.

```bash
set -euo pipefail
source .venv/bin/activate
study=output/mechanism-integration-20261228
key=packet_52ca5ef9cff2925b
packet="$study/entry/inputs/$key"
request="$study/entry/requests/hybrid/$key.json"
out=output/one-discovery
mkdir -p "$out"
discover_task() { python scripts/run_experiment.py discover "$@"; }

discover_task fit "$packet" "$request" "$out/fit" | tee "$out/fit.json"
pin=$(jq -er .artifact_sha256 "$out/fit.json")
reading=$(jq -er .interpretation "$out/fit.json")
discover_task fit "$packet" "$request" "$out/fit" --verify
discover_task review "$packet" "$out/fit" "$pin" "$reading" > "$out/review.json"
```

Repeating the same command resumes saved computations. `--verify` requires existing receipts and rebuilds decisions. Keep the returned digests outside the checkpoint tree. The full-precision model is in `fit/result.json`. The review gives rounded equations for reading, role assignments, the units of the solver coordinates, original obligations and reasons for decisions. Check `initial`, `revision`, `final`, `full_formal_support`, `open_clauses` and `physical_identity` separately. A retained alternative has its own evidence. A result with `status=no_eligible_fit` is an explicit failure. The `--with-controls` fit option additionally runs the matched coefficient-only comparison in isolation.

Supply a new JSON file with `packet` and a nonempty `batch` of objects containing a distinct `slot` string and a `schedule`. Each schedule contains `time`, `initial`, `inputs`, `auxiliaries` and `covariates` in public units. Use empty objects for unneeded dictionaries. Initial target values and externally known schedules are allowed. Future target measurements are rejected.

```bash
discover_task forecast "$packet" "$out/fit" "$pin" schedules.json "$out/predictions"
discover_task forecast "$packet" "$out/fit" "$pin" schedules.json "$out/predictions" --verify
```

Compare each `selected` and `served` ID in `predictions/forecasts.json`. A fallback carries explicit issues and never receives scientific support by inheritance. Scoring belongs to a separate evaluator.

## Check what an internal state might mean

Optional first step, **before opening extra observations**. Ask which comparisons could distinguish the retained models. Multiple `--dossier` arguments may be used for different runs of the same task. The result can be empty if comparable supported rivals do not exist.

```bash
discover_task design "$packet" "$out/design" --dossier "$out/fit" "$reading" | tee "$out/design.json"
design=$(jq -er .design "$out/design.json")
```

If an extra measured view exists on the same schedules, supply that public packet and its own cited reading. `extra-reading.json` contains the mapping from cited lines to claims, without a request envelope. An unlinked measurement remains exploratory. Set `extra` to the directory of this second training view.

```bash
discover_task sensors "$packet" "$request" "$out/fit" "$pin" "$extra" extra-reading.json "$out/audit" | tee "$out/audit.json"
sensor_pin=$(jq -er .sensors "$out/audit.json")
discover_task review "$packet" "$out/fit" "$pin" "$reading" --audit "$out/audit" "$sensor_pin" > "$out/physical.json"
discover_task evaluate "$out/design" "$design" --audit "$out/audit" "$sensor_pin"
```

Under each forecast or alternative, `sensors` summarizes predictions after holding out groups from calibration. `observation_models` gives full-panel worst-error bounds only for participants that implement the stated roles. For a proposed absolute measurement tolerance, supply `--limits limits.json` to `review`. This file has `version` equal to 1, `sensors` equal to the audit digest, and `absolute_error` mapping sensor names to finite nonnegative tolerances in sensor units. This optional diagnostic tolerance is separate from the construction request's `limits` and the forecast selection band.

* A positive scale uses a single strictly positive conversion with no offset. The review returns the compatible gain interval at the stated tolerance when one exists.
* A monotone observation function may be increasing or decreasing. The review checks both directions and reports limiting pairs.
* `fixed` uses the saved fitted samples. `relaxed` allows independent coordinates within intervals computed from two integration resolutions. Sensitivity to that choice is an unresolved numerical issue.
* No error assumption is inferred from a low NMSE. Compatibility is conditional on this fitted trajectory. It cannot identify the physical state. The decisions and forecasts stay unchanged.

The `preparation` entry reports how the observed initial values vary. It gives a basis for changes of hidden coordinates that can mix in measured states while preserving common preparation. It also gives a minimum set of independent initial variations that can remove this particular ambiguity, where feasible. With an audit, see `observation_models.affine_coordinates` to check whether the order bound applies under every such change. The calculation assumes exact measured starts.

For separate sealed records, use `discover_task order "$out/audit" "$sensor_pin"` for order bounds and `discover_task units "$out/audit" "$sensor_pin" "$out/units"` for positive scaling. The former also reports exploratory coordinates. Each supports `--verify`. The latter accepts the same measurement `--limits` file.

## Reproduce the nine-system comparison

The [study adapter](../scripts/mechanism_integration/reproduce.sh) is distinct from the generic single-task interface. It needs the local development inputs below. No datasets or language-model outputs are stored in Git.

| Input under the project root | Role |
|---|---|
| `output/independent-verifier-20261227` | Public task and extra-measurement packets |
| `output/orion-flow-language-20261227/programs.json` | Independent formal readings |
| `output/feedback-paths-20261226/proposals.json` | Frozen public sketch records |
| `output/orion-expansion-pilot-20261226` | Intake manifest and public files for the evaluators |
| `../autoformalism-benchmark-expansion-v2.2` | Validation release `007a92dd3f94c23bd5393f45779125499e8fd039` |
| `../autoformalism-benchmark-expansion-v2.3` | Independent release check `3c30bcdabbbdcf13a5db94d9a079a63c1bc34033` |

```bash
source .venv/bin/activate
bash scripts/mechanism_integration/reproduce.sh my-discovery-replay 3
```

Choose a fresh name. Use the same name to resume. The second argument sets worker count. `AF_EXPANSION_22` and `AF_EXPANSION_23` can point to the two pinned releases at different locations. The driver checks the roster, seals decisions including the separate allocation and broad revision controls, predicts before scoring, checks both releases, evaluates withheld channels, and repeats construction with opaque labels. It writes the offline report and CSV tables under `output/my-discovery-replay`. It never requests a test evaluation.

Prediction and scoring need no new language-model calls. Changing the fitting runtime, numerical libraries, or any input may invalidate saved commitments. A new study can legitimately produce different digests. The [study plan](PHASE_C_MECHANISM_INTEGRATION_PLAN.md), [allocation comparison](PHASE_C_REVISION_ALLOCATION.md) and [broad search control](PHASE_C_REVISION_SPECIFICITY.md) explain which comparisons were specified at each point.
