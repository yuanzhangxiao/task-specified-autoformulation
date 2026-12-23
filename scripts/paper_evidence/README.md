# Paper materials for the frozen Phase C study

Start with **BRIEF.pdf** in the materials ZIP. The paper notes are
[contributions and evidence](../../docs/PHASE_C_PAPER.md),
[experiments still needed](../../docs/PHASE_C_PAPER_GAPS.md) and
[why the device fails](../../docs/PHASE_C_FAST_INPUTS.md). In the source checkout
these notes are under `docs/`. The material is a retrospective analysis
of one frozen forecast release and two separate experiments.

## Reuse and checks

* `figures.tex` needs `graphicx` and the three PNGs. `tables.tex` needs
  `booktabs`. Copy the corresponding files into your manuscript project.
  SVG versions allow editing of figure text. Use each table with its
  original caption and denominators.
* `official-variants.csv` and `official-events.csv` hold the 28 and 168
  rows of the forecast analysis. `official-supplement.csv`, `infusion.csv`
  and `meal.csv` identify the T2 contrasts and plotted values. The infusion
  is compared with an in-sample meal reference. The official intervention
  metric is separate.
* `validation-summary.csv` contains training and validation columns by
  policy and split. The other validation files break out panel comparisons
  and the finite search audit. `blind.csv` uses rows N, C and H for the
  true class and columns {N,C,H}, {C,H} and {H} for surviving classes.
* `coverage.csv` identifies the historical development plans by public
  document. Its panel column permits grouping duplicate descriptions.
  A match is a lead for an audit of prior results.
* `device-traces.csv` contains the 26 event traces in the functional
  presentation. The opaque forecasts agree exactly. The three hidden
  quantities are reconstructed **model** states, in the model's own
  coordinates. `device-scores.csv` gives event diagnostics. In
  `matched-windows.csv` the two contributions are ordered query then
  training match. All 312 windows are reported, with the query event
  excluded from its own pool when applicable. Search on the 51 fitted
  state vectors per segment precedes looking at the output differences.
  Endpoint bounds use all 3,200 numerical stage pairs. They condition
  on fixed state paths and the sensitivity restriction in the notes.
* `paper.json` contains checks and aggregate evidence. `sources.json`
  lists exact hashes of the three underlying study archives and the
  files used for the brief. The public byte digest of the ZIP covers the
  final PDF too. Keep held-out outcomes and analysis files away from
  model development and selection.

With the extracted checker and the original ZIP in the current directory,
use Python 3.11 or later. No project installation is needed.

```bash
python3 -I -S check.py phase-c-paper-materials.zip
```

This recounts the overall mean and median, coverage, fit counts, the
validation contrast, blind-class arithmetic, device scores and endpoint
bounds. It takes the stage distances as supplied. Reconstructing those
distances requires the sealed model and the project environment.

## Rebuild from the project checkout

The script reads only the already registered forecast method, requests,
answers and scored records. It verifies all four device presentations and
both task difficulties, restores the registered integrator's stages for
the hard task and matches its saved outputs. It never fits a model or
issues a different forecast. The independent score checkers also verify
the three upstream publication packets. Historical plans are read as
JSON from Git object `983c4c4784093b79da460855023f3fc3f52df661`.

Run from the root of the project with the registered Python environment
and source checkout. These commands assume the original local release
paths. Supply `REPORT_PYTHON` for a Python interpreter with ReportLab 4.4.9
if the project environment lacks it.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0 MPLBACKEND=Agg
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1 BLIS_NUM_THREADS=1

work=output/formal-test-20261223
study=output/phase-c-paper-20261223
source_dir="$study/source"
test_archive="$work/review/TEST.zip"
ablation=output/formal-ablations-20261223/review/COMPARISONS.zip
assessment=output/ordered-assessment-20261223/review/EVIDENCE.zip
brief=output/pdf/phase-c-paper-20261223.pdf
bundle="$study/packet"
archive="$study/phase-c-paper-materials.zip"

python -m scripts.paper_evidence.device \
  --train output/formal-freeze-20261223/main --val output/formal-validation-20261223 \
  --test "$work" --out "$source_dir/device"
python -m scripts.paper_evidence.evidence \
  --test "$test_archive" --ablation "$ablation" --assessment "$assessment" \
  --method "$work/method/method.json" --device "$source_dir/device" \
  --out "$source_dir/results"
python -m scripts.paper_evidence.materials \
  --test "$test_archive" --ablation "$ablation" --results "$source_dir/results" \
  --device "$source_dir/device" --out "$bundle"
"${REPORT_PYTHON:-python}" -m scripts.paper_evidence.brief "$bundle" "$brief"
python -m scripts.paper_evidence.publish "$bundle" "$brief" "$archive"
python -I -S scripts/paper_evidence/check.py "$archive"
```

Split and study checkpoints have immutable parents. A partial replay
restores missing intermediate stages. Rerunning a completed release
verifies the saved numerical results. Use a new directory for a clean
replay, a changed source or a different renderer. The study hashes refer
to the original numerical environment. A different numerical result must
be investigated before reuse.
