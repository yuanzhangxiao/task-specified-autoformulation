# Reproducing the Milestone 5 test evaluation

[Results](PHASE_C_FORMAL_TEST.md) · [Design](PHASE_C_FORMAL_TEST_PLAN.md) · [Method](PHASE_C_FORMAL_FREEZE.md) · [Score audit](../scripts/official_test/audit.py)

The experiment ran on the Mac mini in the [registered environment](PHASE_C_FORMAL_EVALUATION.md).
Keep all files containing test answers outside construction, prompts, fitting
and selection. Repeating any of the checks on the same publication adds no
new experimental observations.

## Recover the main numbers without the training code

The local review is in `output/formal-test-20261223/review`. Open
`REPORT.html` offline or use the [standalone Python checker](../scripts/official_test/check_packet.py).
The archive includes a copy of the checker. The command below uses the
version in the checkout. Compare the archive digest **first** with
`766aeb33b27afd5e21a4a43cbfc3cac1ed1a77e6c1faf1e9307d731d8168d221`.

```bash
packet=output/formal-test-20261223/review/TEST.zip
shasum -a 256 "$packet"
python3 -I -S scripts/official_test/check_packet.py "$packet"
```

This checks archive members and recomputes errors using the forecast and
target tables. Expect 28 presentations, 16 panels, 168 events, 240 target
histories, 73,440 scored samples, mean 0.07373013122499104 and panel mean
0.06452864714029873. It takes the supplied scales as given. Checking the
scales against training observations requires the full audit.

## Verify the complete local evaluation

From the checkout root run

```bash
bash scripts/official_test/replay.sh
```

The [launcher](../scripts/official_test/replay.sh) uses `.venv` and requires
the original private source specifications in `data_raw`, the authenticated
development release in `artifacts/phase-c-development-final-v2` and the
following work directories under `output/`.

| Location | Role |
|---|---|
| `connected-rehearsal-20261222/inputs` | Training inputs for the independent audit |
| `formal-freeze-20261223/main` | Frozen method archive, manifest and training assessment |
| `formal-validation-20261223` | Earlier locked validation scores and requests |
| `formal-test-20261223` | Test publication, numerical deployment, checkpoints, predictions and scores |

The launcher requires a matching completed intake commitment before the
custody command can run. It checks the complete published reference
inventory. It refuses an unavailable or different publication. Existing
numerical checkpoints are verified and reused. Failed partial work can be
resumed with the same command. The scorer recomputes all scores and checks
the existing files. The review then reconstructs its ZIP in memory, verifies
the numerical recount and compares the resulting bytes to the publication.

To check forecasting from an **empty checkpoint directory**, run the following
after the deployment has been verified. The directory `qa/serial` already
contains this separate check on the original machine. Use a new subdirectory
for a genuinely cold numerical replay. The predictions must compare exactly.

```bash
set -eu
umask 077
export PATH="$PWD/.venv/bin:$PATH" PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
export MKL_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1 BLIS_NUM_THREADS=1 RAYON_NUM_THREADS=1
libdir=$(python -c 'import sysconfig; print(sysconfig.get_path("purelib"))')
(
  cd output/formal-test-20261223/predictor
  export PYTHONPATH="src:.:$libdir"
  python -S -m scripts.formal_evaluation issue --method method \
    --expect-method 0019551efd9c3ad9e685eea692118e2fc7546fb3445093dd8516081b39af43a1 \
    --requests requests.json \
    --expect-requests d2b17edcf2e29c7819c0d04fa58fe496f0bb4998ee212d9cf4847ec76fcef105 \
    --out ../qa/serial --workers 1
  cmp ../issued/predictions.json ../qa/serial/predictions.json
)
```

The forecast process uses the registered deployment directory with Python
site initialization disabled. It accepts no path to the answer key. The
development packets and answer verification run in other processes. This
checks information flow, without physical isolation of the machine.

## Provenance of the release

1. The [schedule registration](../configs/phase_c_heldout_design_v1.json)
   at `cbb41014` preceded test generation. The [custodian](../scripts/official_test/custody.py)
   and [deployment](../scripts/official_test/deploy.py) were committed at
   `e6237baa`. The original release used `custody preflight` followed by
   `prepare` at the same paths as in the launcher, with four workers and
   the preflight plan `4bd468782b82c07ed1b8e24abb7043c66d3a0b605043cfcb027e3437042dea85`.
   The reference generator used all reserved schedules in order and the six
   registered basin schedules. The operational launcher verifies the existing
   publication only.
2. The [pre-score commitment](../configs/phase_c_heldout_forecasts_v1.json)
   at `76d0ea57` records the original four-worker predictions. A fresh serial
   run and a resumed run reproduced those predictions before scoring. The
   scorer reads the key after verifying the method, request, model and
   complete forecast record. The intake and score plans have separate
   identities.
3. The [post-score commitments](../configs/phase_c_heldout_results_v1.json)
   at `ccfadd6c` bind the score, reconstructed equations and separate
   numerical audit. [Orion's audit functions](../scripts/orion_validation_audit.py)
   reconstruct metrics from arrays and use the original feature records.
   The [equation check](../scripts/official_test/equations.py) repeats numerical
   integration with a different Runge–Kutta formula. These checks require
   no training changes.
4. The [review](../scripts/official_test/review.py) compiles the browser
   viewer, CSV tables, model equations, supplementary response check and
   receipts into the local research packet. The [six-page brief](../scripts/official_test/brief.py)
   uses that packet alone, plus ReportLab 4.4.9. To render the PDF with a
   Python environment containing ReportLab run

```bash
python3 -m scripts.official_test.brief output/formal-test-20261223/review/TEST.zip \
  output/pdf/phase-c-test-brief-20261223.pdf
```

The PDF SHA-256 on the rendering machine was
`74bdaef3275fcfc46d4a318a373a8b2a1de5d576afe0363a5cc5b202921a73b1`.
The local numerical files, answer keys, fitted models and review packages
are excluded from version control.
