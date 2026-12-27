# Verification of the nine-system process comparison

26 December 2026 · [Findings and equations](PHASE_C_PROCESS_EVIDENCE_RESULTS.md) · [Protocol](PHASE_C_PROCESS_EVIDENCE_PLAN.md)

## Check the shared report

Open `output/process-evidence-20261226/REPORT.html` locally. The system menu covers every system. The comparison menu includes alternative equations when available. Switch to training to inspect all fitted events. The plots, measured starts, data, models and comparisons are embedded. Extract the package first for the links to the CSV tables.

A separate standard-library verifier reads the ZIP without extraction. It checks the externally supplied ZIP hash, file list and manifest. It independently calculates the training population standard deviations from the data, verifies the common measured starts and recomputes the post-start errors from every plotted prediction. It compares the JSON, per-output CSV rows, choice identities and policy aggregates. Python 3.10 or later is sufficient.

```bash
python3 -I -S scripts/process_evidence/verify_package.py \
    output/process-evidence-20261226/process-evidence.zip \
    fe5436558b688ebfb52da5eca4293683a409ec90f56bc9da7141788de8b4e956
```

The expected coverage is 336 training and 84 validation equation–event combinations across 21 fitted equations. The 964 policy–event scores use **36 distinct validation events**. Repeated policy labels often reuse exactly the same equation. The archive check cannot establish how an equation was selected or whether it has a unique physical meaning.

## Recreate the report in the research checkout

The replay below uses the original public and training records and the 204 actual Qwen3.8-27B calls cached for this extension. ACES jobs 2623388 and 2623494 produced 66 and 138 replies respectively, for 140,116 reported tokens across both jobs. The second batch includes the new wording controls and was used after selection. The commands never submit jobs. They require the saved records, including the [earlier combined construction](PHASE_C_JOINT_CONSTRUCTION_REPLAY.md), the two separate text and equation review receipts in `output/orion-process-review-20261226/` and the [stationary comparison](PHASE_C_STATIONARY_CONTROL.md). The ZIP alone suffices for checking scores, not for regenerating proposals or running fits. The file digests below refer to JSON content commitments, except the raw archive hash. Use the original Python 3.12.16 environment with NumPy 2.3.5, SciPy 1.16.3, CasADi 3.7.2 and the same plotting environment for exact reproducibility.

The release-side validation wrapper is run in the sibling public development checkout at commit `007a92dd3f94c23bd5393f45779125499e8fd039`. It constructs opaque requests from the training lock, checks that predictions are invariant under reversed request order and only then scores. No candidate is fitted or chosen on those answers. The review, independent solver and package generator operate downstream. No official test or private command belongs here.

```bash
set -eu
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
sd=output/process-evidence-20261226
export MPLBACKEND=Agg MPLCONFIGDIR="$PWD/$sd/mpl" XDG_CACHE_HOME="$PWD/$sd/checks/cache"
xp=output/orion-expansion-pilot-20261226
rp=output/orion-process-review-20261226
exp=../autoformalism-benchmark-expansion-v2.2
sc="$PWD/scripts/joint_construction/validation_packet.py"
target="$PWD/$sd"
pilot="$PWD/$xp"
public=64701772a2d969ba63afc203fc92fc6351d6062e5793047a98cf442289125601
response=cd51ce756356ce38885cf87d705a35292ee5807a071157a2b70e57b199d5fd8c
fit=fdcbc8cfcce0266dcacf7d76cea96da339ec92beb5c2a499feb7357ea0d3cefd
selection=f325a5755758e4e988c46c350d03d6c41d0071b84c188db6bdebec84aa0f7bc1
lock=8fe7affc09deba0118eab977ab753861d73845933f33cd8040a432c6a5e911cc
requests=cc3bff28dfbcd814f6517d0bb466ae1a0661d39ca6a9b54b43c02e26ce501ef4
predictions=4ebf6c82ae750df57015c351f9ee1b4d64d62a2c485a89dc7c35929a846ce102
scores=8ce8daf4ee23d7967ee84c00c7a6ac5c929a5060eeecaacddf89c86fcd5cc5be
verification=d1c2c70f58050541e37051b57000bb8100eb37aa60eb5c3307cab61322a95c4a
index=9612c4e547cf56808309537872a11a575eb5b3d501d6fdd2cdc8527338cc6d2d
statements=e23621929712143d93f4d0708bc1295957a166aa7c84fc676afbccf4071fa3f3
verdicts=962bba5792215b01db88308c7e219e5954b9d2607955bf9e837b3e8cb12daafa
masked=4c7245d6337e74c9748e06d70cccbc439f5516d5ea50fddb8d4c9926cc2855f8
critique=bdfd08616827169534b92522296488f1e65f4ad0656f179eb11dcd6bc8de6dc7
controls=cc0b5f206dbde8bbdc4c68a2c8028162a196b03d1d7ebb197e41327835e89e63
stationary=53c64567c54c408bcaa7f2cd03718b996aaa65331c78e78ef520406b45975a18
# Public calls already exist. Verify every stored receipt and consensus.
python -m scripts.process_evidence.campaign "$xp" "$sd" --collect "$public"
python -m scripts.process_evidence.study output "$sd" "$response" --workers 2
python -m scripts.process_evidence.selection output "$sd" "$response" "$fit"
python -m scripts.process_evidence.selection output "$sd" "$response" "$fit" --reverse
python -m scripts.process_evidence.review output "$sd" "$selection"
python -m scripts.process_evidence.serve freeze output "$sd" "$selection"
# Development validation. Supply schedules and starts in the clean release checkout.
development_packets() (
    cd "$exp"
    export PYTHONPATH="$PWD/src:$PWD"
    action=$1
    shift
    python "$sc" "$action" "$target" "$pilot" "$lock" "$@"
)
development_packets requests
python -m scripts.process_evidence.serve predict output "$sd" "$lock" --requests "$requests"
python -m scripts.process_evidence.serve predict output "$sd" "$lock" --requests "$requests" --reverse
development_packets score --requests "$requests" --predictions "$predictions"
development_packets score --requests "$requests" --predictions "$predictions" --replay
# The later audits cannot change the locked files.
python -m scripts.process_evidence.masking output "$sd" "$response" "$fit"
python -m scripts.process_evidence.verification output "$sd" "$predictions"
python -m scripts.process_evidence.controls "$sd/controls" --workers 2
python -m scripts.process_evidence.entailment "$xp" "$sd" --collect 88fad70029900e23ce55b0ff0482f423a10fe51e383ac7cb44d5c26df2626a20 "$response"
python -m scripts.stationary_control verify
python -m scripts.process_evidence.report output "$sd" "$rp" \
    "$scores" "$verification" "$index" "$statements" "$verdicts" "$masked" \
    "$critique" "$controls" --stationary output/orion-stationary-control-20261226 "$stationary"
python -I -S scripts/process_evidence/verify_package.py "$sd/process-evidence.zip" fe5436558b688ebfb52da5eca4293683a409ec90f56bc9da7141788de8b4e956
```

To reproduce the numerical work from scratch against the same immutable receipts, add `--verify` to the study, verification and controls commands in that order. On a normal resume, the study reuses verified completed slots, then runs any missing fits. With `--verify` it recomputes every fit and compares to the existing seals. The original 248 attempts produced the same training identifier after recomputation. Training selection, issued curves and validation scoring each reproduced in reverse order. During the original development run a JSON conversion error on a numerical Boolean stopped one attempt. The failed run was isolated, the conversion corrected, and the registered cohort completed in a fresh ledger.

The equation export, training curves and independent re-integration have identifiers

| Record | Content commitment |
|---|---|
| `review/equations.json` | `8ed80d0a828b4620edc66a7bb6a46e96085e673012b050d0a8952098d8012a78` |
| `review/curves.json` | `cb588d2f5be459da27ff7f1b206ab9f90d2dda51d9416460aa93e771f9292845` |
| `independent/manifest.json` | `d1c2c70f58050541e37051b57000bb8100eb37aa60eb5c3307cab61322a95c4a` |

The independent DOP853 replay read only the input schedules, permitted starts, coefficients and submitted predictions. The largest absolute difference on a primary trajectory was \(6.68\times10^{-6}\) training standard deviations. The largest difference across all comparison curves was below \(1.89\times10^{-5}\). The [coverage experiment](PHASE_C_READOUT_COVERAGE.md) and [ranking join](PHASE_C_BALANCE_SCREEN_RESULTS.md) are separate training-only analyses. Replaying either cannot modify the forecast comparison.

## Illustrate the two kinds of recovery

After verifying the same ZIP, the plotting utility takes all paired training trajectories where control subtraction alone would have hidden a failure of the refit, and both views pass for the revision. It validates both signed peaks and endpoints against the saved decision evidence. It does not choose events by task name, step size or validation outcome.

```bash
sd=output/process-evidence-20261226
PYTHONPATH=src:. .venv/bin/python -m scripts.process_evidence.recovery_plot "$sd/process-evidence.zip" fe5436558b688ebfb52da5eca4293683a409ec90f56bc9da7141788de8b4e956 "$sd"
```

This produces `recovery-1.png` for the two eligible examples. The middle and right axes use the same scales within each row. Subtracting the changing prediction for a fixed-input event explains the difference between them.
