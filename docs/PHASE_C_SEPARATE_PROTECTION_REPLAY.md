# Reproducing the separate trajectory protections

[Results](PHASE_C_SEPARATE_PROTECTION_RESULTS.md) · [Plan](PHASE_C_SEPARATE_PROTECTION_PLAN.md) · [Equations and training checks](PHASE_C_SEPARATE_PROTECTION_METHOD.md)

The experiment adds one optional step to the existing construction and selection pipeline. It changes only the coefficients of an accepted equation. The previous service, including its ordered backup equations, is the control. The current deployment reference stays unchanged. The experiment uses public training and new synthetic commands. No official evaluation data are needed.

## Run one public problem

Use the project environment from the repository root. The numerical run used Python 3.12.16, NumPy 2.3.5, SciPy 1.16.3, CasADi 3.7.2 and single-threaded numerical libraries on Apple silicon. The implementation in `eff70319` and the plan in `cdea2f30` precede the extra analysis. The method digest below includes the earlier constructor and the fixed numerical protocol.

The following is a complete local example using a [synthetic public packet](../tests/test_scratch_transfer_registry.py) and the [fit and prediction interface](../tests/test_separate_protection_transport.py). It works without any study archive. For another problem, skip the fixture generation and set `packet`, `request` and `questions` to your own files. Use an empty workspace.

```sh
set -eu
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
mkdir -p output
dest=$(mktemp -d "$PWD/output/refit-demo.XXXXXXXX")
echo "$dest"
packet=$(python - "$dest" <<'PY'
import json
import sys
from pathlib import Path
from scripts.feedback_paths.integrate import inputs
from scripts.model_discovery.inputs import load
from tests.test_scratch_transfer_registry import prepare

dest = Path(sys.argv[1])
item = prepare(dest)
packet = dest / item["packet"]
rows = load(packet, dest / item["request"]).data.rows
batch = [{"slot": str(i), "schedule": inputs(r)} for i, r in enumerate(rows[:3])]
(dest / "questions.json").write_text(json.dumps({"packet": packet.name, "batch": batch}))
print(packet)
PY
)
request=$dest/public/box/request.json
questions=$dest/questions.json
python -m scripts.separate_protection.single fit --root "$dest/work" \
    --packet "$packet" --request "$request" > "$dest/fit.json"
python -m scripts.separate_protection.single fit --root "$dest/work" \
    --packet "$packet" --request "$request" --verify > "$dest/replay.json"
cmp "$dest/fit.json" "$dest/replay.json"
pin=$(python -c 'import json,sys; print(json.load(open(sys.argv[1]))["pin"])' "$dest/fit.json")
python -m scripts.separate_protection.single predict --root "$dest/work" \
    --packet "$packet" --request "$request" --pin "$pin" \
    --schedules "$questions" --dest "$dest/delivery.json"
```

The CLI runs all three fitting objectives for comparison and exports the strict decision. A null `selected` means it retained the previous choice. That service may still have a valid primary. Check `status`, `continuation`, `starts`, `equations` and `primary_sign` separately. No language model is needed for this example. The optional model and reply flags use the inherited, logged proposal protocol. A pending proposal request has no final fit digest.

The questions object contains `packet` (the directory name) and `batch` (a list of distinct string slots and their schedules). Each schedule gives `time`, `inputs`, `auxiliaries`, `covariates` and the measured `initial` values. Do not supply later outcomes. Prediction checks both traversal orders. Inspect each response's `forecast.served`, `forecast.selected`, `forecast.curve.fallback` and the corresponding `delivered_by_certified_primary`. The mathematical guarantee of the primary does not transfer to a different equation.

## Recheck the locked studies

The following shell block uses the local, untracked study archives. It needs no network, new fitting, proposal generation or reference simulation. It verifies the original release bytes first. It then rechecks decisions and model ownership, the independent integration records, all scores, the veto breakdown and the sensitivity checks at the saved points. With `--verify` the integration stages authenticate the saved numerical records. They do not solve the ODEs again. Use a separate empty destination and omit `--verify` on the first pass of `replay` or `grid` to independently recompute those integrations.

```sh
set -eu
source .venv/bin/activate
export PYTHONPATH="$PWD:$PWD/src" PYTHONDONTWRITEBYTECODE=1
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
method=$(python -m scripts.separate_protection.panel --identity)
test "$method" = 41398acb18c9c5d0c06ec7f1aa4101de625e5b7e037e96d8d49ed9e9fb0f4ae7

check_release() {
    test "$(shasum -a 256 "$1" | cut -d ' ' -f 1)" = "$2"
}
verify_study() {
    study=$1
    base=$2
    peer=$3
    inputs=$4
    schedules=$5
    submission=$6
    scoring=$7
    audit=$base/audit
    echo "$study"
    check_release "$base/release-inputs.json" "$inputs"
    check_release "$peer/schedules-release.json" "$schedules"
    check_release "$base/release-forecasts.json" "$submission"
    check_release "$peer/scoring-release.json" "$scoring"
    training=$(python -m scripts.separate_review.ledger --base "$base" \
        --study "$study" --dest "$audit/training" --verify)
    replay=$(python -m scripts.separate_review.replay --base "$base" \
        --study "$study" --custody "$peer" --pin "$submission" \
        --dest "$audit/replay" --verify)
    outcomes=$(python -m scripts.separate_review.outcomes --base "$base" \
        --study "$study" --custody "$peer" --pin "$scoring" \
        --dest "$audit/outcomes" --verify)
    printf '%s\n' "$training" "$replay" "$outcomes"
    python -m scripts.separate_review.gates --audit "$audit" \
        --training "$training" --outcomes "$outcomes" --verify
    python -m scripts.separate_review.precision --audit "$audit" \
        --replay "$replay" --outcomes "$outcomes" --verify
}
verify_grid() {
    python -m scripts.separate_review.grid --base "$base" --tag "$1" \
        --public "$2" --pin "$inputs" --dest "$audit/grid/$1" \
        --note docs/PHASE_C_SEPARATE_PROTECTION_GRID.md --verify
}

verify_study familiar output/orion-separate-protection-20270102 \
    output/astra-separate-protection-20270102 \
    899a0d27e87cb36e66f251f66a1bf577f1efd31af9618ba24f92075e5dee6107 \
    df820f2ea90627a0adc5e3906e1c41f289555917151f1f1d6920ca1e224f6822 \
    3a059afe8d1c9778c92dd03c7011879a4f3a19df5eaa0659ed75b36e1009b8cd \
    292cbcb22f9b1023f588e1845d72cdcd05663663383191a31086000a3454c276
verify_grid dev output/astra-robust-transfer-20261231
verify_grid fresh output/astra-integration-20270101
verify_grid transfer output/astra-completion-transfer-20270102/public

verify_study novel output/orion-protection-transfer-20270102 \
    output/astra-protection-transfer-20270102 \
    098beb0be49fcd419783bc824eb2e655a33b8a544aea61a7d92d2358d3f64dca \
    b34bef74fc9d8170f2738a13601a2039e11476c6e8a1b2c2849edfbd1769bd65 \
    30b8d6024d5c536dc79b93d40892b01c027e1d31de083bb4c10414baaab9088a \
    5fe7b7a14782f6e5b6791609899f7ee3f10202b6d87d33d4f64caa57d7aa8d08
verify_grid novel output/astra-protection-transfer-20270102/public
```

Expected embedded SHA-256 digests, in the order printed. Embedded digests refer to canonical content without the digest field. The four literals in each `verify_study` invocation above refer to raw file bytes.

| Stage | Familiar | Unfamiliar |
|---|---|---|
| Training audit | `072800899a9cdde7bb64b06cacfd50d33dfbb5d9a9ab3a4144ec472c5ba9479e` | `a3dc3150c7d29b708d75f4050a7555bc2f5f4e956b78c9b875c97d919a9faa87` |
| Issued model audit | `17055811e818f8ce9490e16000916dbdf15dcb8db84e237e586b5292788b655f` | `9d869a64dd3e13c2981235bff92fafc386b9a3f6ab6f568ab32307ab19752dbf` |
| Score reconstruction | `59f418cbf2371b58d66463a94d47f5084f2ecfa12a752b9f1d5ffe660ca6e6c4` | `06076b93665b197f9af49a6a46617584c5886aea3b74a1b842511ea47feb1f78` |
| Rejection reasons | `094b427f89729de06fb5cfb4af65b99607f56610c002679d1da50a103addb99a` | `9096b78fd5b7283d2bb1f87c7f4ff959c2d25a29cd95a5e2bddc31df1c76038f` |
| Score sensitivity | `802e2b342849fb63a0828fdadf68b556fd47282009b597d7a84eaf997fd20595` | `f75d89938ef05dc4ad388ab9e12cd0e9bf3ddbcfe218f1d8cbcecf3ed738b7a7` |

The remaining lines are the training resolution checks. The familiar order is `dev`, `fresh`, `transfer`.

| Panel | Grid digest |
|---|---|
| 48 | `b3a909279f1a02a40e541a7e12a7833c5f96470a32ff3023e218a6fee45ce0c3` |
| 24 | `4ad5baa3f8b7fc35466247dec2cf04bd601740d1018ac41e9b935be88c2bc365` |
| 8 | `e94190b309d5f737785c37d3c230509fd24e5db95377c78339b754eac0b710e3` |
| 16 | `61157336995f5c4a31c2008c0a1d6e6f0b8de8d76a896819e4226b24eec11b9f` |

### Where the original fits came from

The [familiar driver](../output/orion-separate-protection-20270102/train.zsh) calls `scripts.separate_protection.panel` with the terminal service and the three earlier training archives needed to recover constraints. These are the exact pins of the previous training records.

| Panel | Public directory under output | Terminal training digest |
|---|---|---|
| 48 | `astra-robust-transfer-20261231` | `3667fa5b8b34d5b9404eb4d23fa09b80ba893301ac31f3de466d58a0d75ed426` |
| 24 | `astra-integration-20270101` | `4ccc3424cb2cc822e920fc9fb0ea7563cef5d6eeae580aead90b8d961045916d` |
| 8 | `astra-completion-transfer-20270102/public` | `48a0a58dc963998c95e0f841948e22cd5ddf7c404dc81ebeef0fd11deaa91bc5` |

For the [unfamiliar driver](../output/orion-protection-transfer-20270102/train.zsh) the only argument is the raw hash of `astra-protection-transfer-20270102/public/manifest.json`, `8e735ec867b1acc6c4c676b59a3dc866234a254c5ab0aff37dfe059900ef48ed`. There are no earlier fits for this panel. All 16 start at the public constructor.

Each driver ran first in normal order and then with `--verify` in reverse order. Reuse the same invocation after an interruption. A completed checkpoint is validated by content, and a missing checkpoint in verification mode is an error. A replay recomputes the admission of stored optimizer finalists. A completely fresh machine run can have different raw receipts because the work records include timings. Protect the original archives from replacement.

The [custody scripts](../scripts/separate_protection/release.py) bind training choices before requesting any future schedules. For each base, `release training --study STUDY --base BASE` writes `release-inputs.json`. After a schedule release, `release forecasts --study STUDY --base BASE --custody PEER --sha SCHEDULE_DIGEST` verifies the issued results in both orders and writes `release-forecasts.json`. Use the module prefix `python -m scripts.separate_protection.` before `release`. Both forecast releases were closed before either reference evaluation. The scores, later checks and equation catalog are read-only consumers of those decisions. The archives remain local. The code repository contains no packets or generated response data for this study.

## Numerical work

All 154 eligible assignments received one start per objective. Each start had a 108-call limit and at most two independently evaluated endpoints. The joint screen and the strict selection used the exact same finalists as their respective controls and spent no extra optimizer calls. The optimizer can stop for a small local change before reaching the cap.

| Objective | Calls | Starts using 108 | Endpoints | Distinct numerical starts | Calls on distinct starts | Endpoints on distinct starts | Seconds on distinct starts |
|---|---:|---:|---:|---:|---:|---:|---:|
| Levels | 5,713 | 23 | 294 | 101 | 3,797 | 193 | 53.12 |
| Joint | 8,991 | 50 | 294 | 101 | 5,837 | 193 | 80.93 |
| Guided | 15,108 | 109 | 307 | 101 | 9,804 | 201 | 128.67 |
| Total | 29,812 | 182 | 895 | 303 | 19,438 | 587 | 262.73 |

The first three columns count assignments including repeats. The distinct count uses the numerical cache key, which includes the training evidence, start, constraints, inherited protections, objective and method. Of 109 guided starts that used all 108 calls, 108 returned the evaluation-limit code. Exhausting the budget does not diagnose a structural limitation. The time column adds recorded elapsed durations of distinct starts. It excludes the other pipeline stages and parallel overlap.

The 192 assignment records sum to 1,472.82 worker CPU seconds. These include constructing the 16 new services and reading the 80 familiar ones, qualification, optimization and checks. The old services' original construction time and the separate reverse verification are excluded. The training probes gave 41 prior failures across 3,954 assignment-level checks. The candidate reviews made 17,030 probe comparisons. A failed prior probe did not license a newly failing probe elsewhere. These are stress checks without reference outcomes.

## Audit trail and limits

* In each study the `audit/training/TAG` tables cover invitations, finalists, effort and choices. The `audit/gates/TAG.csv` table keeps one comparison per assignment and control, including declines.
* The `audit/replay/integration.csv` table retains the actual provider, fallback status and independent numerical discrepancies. For 4,508 distinct served records the biggest pointwise discrepancy was 0.001056 training SD. [Resolution](PHASE_C_SEPARATE_PROTECTION_GRID.md) and [comparison diagnostics](PHASE_C_SEPARATE_PROTECTION_DIAGNOSTIC.md) are conditional on the fixed equations.
* Each `audit/outcomes/TAG` stores the reconstructed event and system tables. Across all four panels, 805,504 numerical comparisons to the independent scoring releases agreed to a maximum absolute difference of 1.78 × 10⁻¹⁵. An initial reverse check exposed order dependence in the serialization of the list of increased event losses. The reporting code now orders cases before aggregating. The initial recount is retained under `audit/initial-recount`. All 16 CSVs were byte-identical before and after the change. The four summary payloads match after removing the code registration and the resulting digest. No fitting, forecast or selection changed.
* The [complete catalog](../output/orion-separate-protection-20270102/audit/catalog/README.md) groups primary equations with identical coefficients within system. It gives the units, the initial values, the exact parameters in the linked JSON and the separate forecast results for all six policies. Its embedded digest is `1f21429f8a67f08802d92596a1d0af1927e1eaafa971e06df378e797d36c6ef9`. Run `python output/orion-separate-protection-20270102/atlas.py --verify` to check it.
