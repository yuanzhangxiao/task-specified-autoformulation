# Replaying the nine-system development comparison

26 December 2026 · [Results and interpretation](PHASE_C_JOINT_CONSTRUCTION_RESULTS.md) · [Prospective comparison](PHASE_C_JOINT_CONSTRUCTION_PLAN.md) · [Fitter](PHASE_C_JOINT_FITTING_PLAN.md)

## Read or check the evidence

The viewer is self-contained. Extract the evidence archive before opening `REPORT.html` if you also want its CSV links to work. Use the system selector to change the public requirements. Select an equation to add its curve. The selector shows the fitted mathematical coordinates, any available conversion to original units, the automatic checks, and the independent reading. Chemotaxis includes separate scientific alternatives.

The ZIP contains the public development curves within the viewer, the fitted equation export, Orion’s assessment, the numerical summary, tables and methods. It excludes raw LLM responses, training data, private cases and execution caches. To reproduce the displayed scores from the archive, use Python 3.11 or later from the project checkout. No third-party packages, extraction, integration or browser are needed for this check.

```bash
jo=output/joint-construction-20261226
python -I -S scripts/joint_construction/bundle.py "$jo/nine-systems-20261226.zip" ad146a29915b8d4ee5a62c7ee7fc8f63648e671124310f015ffb6957cccc129c --verify
```

The verifier checks the externally specified audit digest and the linked review and equation digests. It recomputes each target’s post-start NMSE from the curves embedded in the viewer and the saved training standard deviations. It checks the CSV, displayed scores and policy means, covering **736 policy-event rows on 36 distinct events**. Several policies selected identical equations. The checksum list is for file integrity. This check does not independently certify how the fits were obtained.

| Table | Row unit |
|---|---|
| systems.csv | One system and selection policy. Optional alternatives appear only when available. |
| events.csv | One requested trajectory per policy with target errors, selected and served models, fallback and coverage flags. |
| requirements.csv | One extracted check for a displayed equation. Missing citations are listed separately in the viewer. |
| graphs.csv | Counts of distinct structures by system and construction policy, excluding inherited parents. |
| fitting.csv | One graph and parameter start, including failed endpoints, training bounds, missing criteria and work. |
| matched.csv | Validation differences on the same systems, grouped by the before and after automatic decisions. Positive contributions reduce average NMSE. |
| nominations.csv | Graphs retained in the training-only removal controls. |
| previous.csv | Earlier method, system and training assignment with both choices. |
| prior_hybrid.csv | Earlier hybrid forecasts grouped by automatic result and choice change. |

## Reproduce from local ledgers

The commands below use the original project checkout and the previous, immutable [hybrid](PHASE_C_FEEDBACK_PATHS_PLAN.md) and [selection](PHASE_C_HYPOTHESIS_SELECTION_PLAN.md) ledgers in `output`. They are research replay commands. A fresh clone and the small ZIP alone lack the cached proposals, parent fits and fitting packets. The original environment used Python 3.12.16, NumPy 2.3.5, SciPy 1.16.3 and CasADi 3.7.2. Reuse the same code and numerical environment when checking exact seals. Use a new output root and independent registration for any change. The ledger refuses a conflicting resume.

The scoring reader runs in a separate, clean, public v2.2 development checkout at commit `007a92dd3f94c23bd5393f45779125499e8fd039`. It checks agreement with the public training release. No test command belongs in this protocol. The archived scientific assessment is an external input to the final report alone.

```bash
set -eu
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export PYTHONDONTWRITEBYTECODE=1 OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1
export MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1
jo=output/joint-construction-20261226
jf=output/orion-joint-fitting-20261226
xp=output/orion-expansion-pilot-20261226
ro=output/orion-route-replay-20261226
bz=output/feedback-paths-20261226
exp=../autoformalism-benchmark-expansion-v2.2
sc="$PWD/scripts/joint_construction/validation_packet.py"
target="$PWD/$jo"
pilot="$PWD/$xp"
joint=7e97aec1099a9402ce75cd7f5757af11d7025d99c6934d16fb6ba7bc3dd65e89
recovery=a5a3910bf8ebe860118eb2488f802ffb7fcb268cc247a6460a99bb3588927654
verified=0bbf0fc7ddcc6d64d0f33489a0cf6db52eb68741a4ddbffa5ab6d9f94b92451d
selected=3c20ca1381a5a3423817e319ae46da3d8c7dc5e0d26d3d30f6b291b1da39ec90
lock=c5f602a345f3f90713bea69a406c63e0852d42e7c89574cb5842f2fce826d2c1
requests=a399b919194fff8383abd8698840c4ef0f1ce64207d13895e97af6aa016bd59f
predictions=7e4e3973803fb499dab88e5f69ea4ce98c6a175569629bbe21ba3954b18944ee
scores=a65547aa991b56a0483d7e89950c19f451b49cfb3299e57daf4b5d248ca57144
review=a004611659907ba2bb0589de7783e9af51833f57356c2aaa9b14af6e7f27d83e
ablation=c5945a55f9418d44f9c0349cb76f83695119b42ec39de4555275885377d3663b
solver=837c8cb4a0fc02f778d54ad7c6ca7456a5c96cf6d0ae91f1630af81c1672c690
audit=ad146a29915b8d4ee5a62c7ee7fc8f63648e671124310f015ffb6957cccc129c

# Use all sixteen training events per task.
python -m scripts.joint_construction.training output "$jo" --workers 2
recover_joint_fits() {
    python -m scripts.joint_fitting.run "$xp" "$ro" "$bz" "$jf/recovery" \
        --joint "$jo/fits" --pin "$joint" --workers 2 "$@"
}
recover_joint_fits
recover_joint_fits --verify
select_joint_fits() {
    python -m scripts.joint_construction.panel output "$jo" "$jf/recovery" \
        "$recovery" "$verified" "$@"
}
select_joint_fits
select_joint_fits --reverse
python -m scripts.joint_construction.review output "$jo" "$selected"
python -m scripts.joint_construction.deploy freeze output "$jo" "$selected"

# Issue only schedules and measured starts. Reproduce every forecast in reverse order.
development_packets() (
    cd "$exp"
    export PYTHONPATH="$PWD/src:$PWD"
    action=$1
    shift
    python "$sc" "$action" "$target" "$pilot" "$lock" "$@"
)
development_packets requests
predict_joint_fits() {
    python -m scripts.joint_construction.deploy predict output "$jo" "$lock" \
        --requests "$requests" "$@"
}
predict_joint_fits
predict_joint_fits --reverse
development_packets score --requests "$requests" --predictions "$predictions"
development_packets score --requests "$requests" --predictions "$predictions" --replay

# Post-decision audits and rendering only.
python -m scripts.joint_construction.replay output "$jo"
python -m scripts.joint_construction.reintegrate output "$jo" "$predictions"
python -m scripts.joint_construction.report output "$jo" "$jf" \
    "$scores" "$review" "$ablation" "$solver"
python -m scripts.joint_construction.bundle "$jo/nine-systems-20261226.zip" \
    "$audit" --build "$jo" "$jf"
```

The review export has digest `6b5ed9354a981e826f90a908f434fcab87d4da2448cfe1afd46525bf7f464f0e`. The original evaluator requires a verified forward and reverse prediction manifest before it integrates any development validation trajectories. The separate DOP853 check reads only the scheduled inputs, starting values, coefficients and committed predictions. Its measurements of solver differences never change the chosen curve. The bundle builder refuses to replace a different existing archive.
