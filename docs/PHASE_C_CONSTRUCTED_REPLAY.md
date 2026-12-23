# Reproduce the blind study or assess a new problem

[Results](PHASE_C_CONSTRUCTED_RESULTS.md) · [Method](PHASE_C_CONSTRUCTED_METHOD.md) · [Design](PHASE_C_CONSTRUCTED_PLAN.md) · [Custody](PHASE_C_ORION_CONSTRUCTED.md) · [One submission](PHASE_C_CONSTRUCTED_RECEIPT.md)

## Read the evidence without running a model

The study folder is `output/constructed-assessment-20261223`. The standalone file `REPORT.html` contains the comparison table and all 288 examples. Select a system, choose a matched pair, inspect individual equations or averages, and switch the scientific statement. The generating curve is an optional overlay drawn after scoring. Each judgment uses all the matched data in its system. Choosing a displayed pair cannot change a judgment.

The single archive `constructed-assessment-evidence.zip` includes the HTML, PNG and SVG figures, three CSVs, the method, LaTeX algorithm, receipts, simulated measurements, hidden design and labels released after scoring, per-system forecasts and decisions in their recorded form, and the independent score. All underlying data are specific to this synthetic challenge. No official benchmark predictions, credentials or private conversations are needed.

* `methods.csv` has one row per method. `decisions.csv` has one row per method and system. `systems.csv` describes each system once. Use the block column for paired uncertainty.
* In `study/issued/<id>.json` the constructed graphs are under `value.menus.graph`. Each has its formula, gain estimates, relative log weight and digests of its mean and coefficient loadings. The design, implementation and input files allow replay of the arrays. `study/assessed/<id>.json` contains observed ranks, compatibility results, the five readings and all decisions.
* `custodian/scored/summary.json` is Orion's independent tally. `study/analysis/summary.json` also records the independent reconstruction of the primary comparisons and the supplementary diagnostics. `MANIFEST.json` binds archive entries. These are evidence files, separate from source control.

From a checkout, the following reader uses the Python standard library. It verifies the manifest and original commitments, compares the per-system records to the submission, recounts every decision and checks both paired intervals. The same `verify.py` is included at the archive root. Links to scripts and other project papers in the bundled notes refer to the repository.

~~~bash
python -I scripts/constructed_assessment/verify.py \
  output/constructed-assessment-20261223/constructed-assessment-evidence.zip
~~~

Expected counts are 288 systems, 264 independent blocks, 12 methods and 3,456 votes. For `graph` the reader should give 155 points, 3 wrong exclusions, 126 effects, 29 instances of memory and 108 disclosed probability vectors.

## Apply the method to a new problem

Use `python -m scripts.constructed_assessment.apply` from the repository root. This command takes no roster, case name, benchmark-specific solver or answer key. It uses only the primary constructed comparison for its output. The research implementation also computes controls internally. The source tree, public input, environment and numerical settings are bound to a run directory. Keep that directory for both stages.

Prepare a public JSON object. In the outline below, substitute arrays for the four capitalized placeholders.

~~~text
{
  "statement": "current_only",
  "background": "x0 must influence y. x1 cannot influence y.",
  "assumptions": {
    "inputs": "exact_held",
    "preparation": "common_exact",
    "noise": "independent_gaussian",
    "assessment": "independent_events"
  },
  "experiment": {
    "query": 3,
    "sd": 0.08,
    "time": TIME,
    "a": {"x": TRAINING_INPUTS, "y": TRAINING_OUTPUTS},
    "b": {"x": ASSESSMENT_INPUTS}
  }
}
~~~

* `time` is a common finite strictly increasing grid. `x` is indexed by event, input, time. `y` is indexed by event, time. Include time zero in each array. Both panels must have identical initial values for each input and a common measured starting output. Inputs are held at the supplied levels until the next knot. Exact inputs and common hidden starts are scientific assumptions. Array validation alone cannot establish them.
* `query` is a zero-based input position. This example examines the fourth input. Its two unrelated background constraints survive construction. An empty string is allowed. The language accepts [formal clauses](PHASE_C_GRAPH_SEARCH.md). Exclude the queried statement from this field. There is one unrestricted real-valued output and room for one to eight input channels under the fixed width of 16.
* `statement` is one of `influence_required`, `influence_forbidden`, `unspecified`, `current_only` or `current_or_history`. Choose the question and the assessment design before seeing assessment outcomes.
* `sd` is the known standard deviation of independent zero-mean Gaussian observation error after the initial sample. Use whole independent events for B. Repeating the same input schedule with fresh measurements is allowed. Match the other inputs and vary the queried one. A return to the same level after different histories permits testing memory. Unsupported assumptions require a different protocol. Do not supply guessed noise or treat fitted residuals as known measurement noise.

~~~bash
python -m scripts.constructed_assessment.apply issue \
  --public public.json --root output/new-assessment
~~~

Retain the printed `issued` SHA-256 externally. The recorded content of `forecasts.json` includes a list of graphs and their post-start mean forecasts in output units. After the commitment, supply independent outcomes as a JSON object with exactly one field `y` in the event order of `b.x`. Use the SHA-256 from issuance in place of `ISSUED_SHA256`.

~~~bash
python -m scripts.constructed_assessment.apply assess \
  --public public.json --root output/new-assessment \
  --issued ISSUED_SHA256 --outcomes independent.json
~~~

Read `assessment.json` under `value`. The `survive` set is the protected result, `assessment` describes the proposed action and `illustration` gives a measured difference where available. The `possible_graphs` list is the subset of retained graphs belonging to surviving classes. It need not contain every possible explanation. The `exploratory_only` weights have no authority to exclude a class. No specification or graph is silently changed. The first B file is bound to this run. Repeating the same commands verifies receipts. Changing B or substituting a different root to try again invalidates a single-assessment interpretation.

## Rebuild the released study from source

These are **post-release reproduction commands**. They use already public identities to check the original run. Blinding cannot be recreated by a reader who knows the key.

The original order was preregistration, publication of anonymous A events and B schedules, commitment of the full graph bank, release of B responses, one submission, validation of that file and release of the answer key. Two agents shared a filesystem. The separation was procedural. The study used separate new synthetic observations, with no training on the official evaluation outcomes.

One intake exception was recorded **before scoring**. Converting normalized log weights to probabilities yielded 44 vectors with an entry just above one, by at most $2.132\times10^{-14}$ (31 constructed, 8 linear and 5 hybrid). The custodian's original validator rejected those components. A separate validation copy permitted at most 128 binary64 machine epsilons above one and kept the unit-sum check. Orion scored the exact submitted bytes, including the original Brier inputs. No fit, weight, label threshold, rank, decision or submission changed. The two `orion_constructed_roundoff` commands below reproduce the validation receipt followed by scoring.

Use the original source tree and project environment. The run used Python 3.12.16, NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3, Pydantic 2.12.5 and CasADi 3.7.2. The paper figure uses Matplotlib 3.10.8. The project lists the packages in `pyproject.toml`. Different numerical libraries, architectures or source revisions can invalidate byte-identical checks. The standalone reader remains usable without them.

~~~bash
source .venv/bin/activate
export PYTHONPATH=src:. PYTHONDONTWRITEBYTECODE=1 PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1 RAYON_NUM_THREADS=1
export BLIS_NUM_THREADS=1 MPLBACKEND=Agg
cust=output/reproduce-constructed/design
dir=output/reproduce-constructed/evidence
set -e
protocol=d783aff2ae36c1872c886f73bded84268fc0a2682c6faacf3e0baa20b8f0eb64
bank=3b3c5c53f20bed9a45b84db9fa80d2f0cb6269b81c2c553461225600e6d5f16f
release=b062feb2f14783dbebfcec9cb10825bc21d4e9f4954b19ef26d5be2cf5635203
answer=4f8a152b8287d5040155bb4539513c8ffae13f736760c8fd31c64450e969ee73
tolerance=9e8e28ce39d5634d42260ad6c55264be0781bd887c0fb5057a9b25d58fa245b5
python -m scripts.orion_constructed.generate prepare --root "$cust"
python -m scripts.orion_constructed.generate publish --root "$cust" --protocol "$protocol"
python -m scripts.constructed_assessment issue --folder "$cust" --root "$dir" --workers 3
python -m scripts.orion_constructed.release --root "$cust" --protocol "$protocol" --bank "$dir/bank.json" --sha256 "$bank"
python -m scripts.constructed_assessment assess --folder "$cust" --root "$dir" --issued "$bank" --release "$release" --workers 3
python -m scripts.orion_constructed_roundoff --root "$cust" --protocol "$protocol" --bank-sha256 "$bank" --submission "$dir/submission.json" --sha256 "$answer" --preflight
python -m scripts.orion_constructed_roundoff --root "$cust" --protocol "$protocol" --bank-sha256 "$bank" --submission "$dir/submission.json" --sha256 "$answer" --validation "$tolerance"
python -m scripts.constructed_assessment.analysis --folder "$cust" --root "$dir" --workers 2
python -m scripts.constructed_assessment.report --folder "$cust" --root "$dir" --out "$dir"
python -m scripts.constructed_assessment.portability --folder "$cust" --root "$dir" --issued "$bank" --workers 3
python -m scripts.constructed_assessment.archive --folder "$cust" --root "$dir" --out "$dir"
python -I scripts/constructed_assessment/verify.py "$dir/constructed-assessment-evidence.zip"
~~~

A fresh replay with three workers reproduced the original public inputs, all issued and assessed case files, the two stage commitments, submission, scoring, numerical analysis, CSVs and HTML byte for byte on the original machine. The original commands took about 13 seconds for issuance and 21 seconds for assessment using multiple CPU workers. Assessment also rebuilds the bank to check that each forecast matches its original commitment. Times cover all comparison arms and exclude generation, scoring, supplementary analysis and plotting.

The supplementary portability check uses the original public packets and the locked training records. It recomputes term sets under unit changes and an input permutation. It reads no B responses or labels. The standalone verifier recomputes which inputs had identical histories over both designs and counts the changes separately for those systems.

The [intake hashes](../configs/phase_c_constructed_receipts_v1.json) identify original bytes. The [registration](PHASE_C_CONSTRUCTED_PLAN.md) and [custodian protocol](PHASE_C_ORION_CONSTRUCTED.md) are part of the identity. The graph model and score data can be verified separately from later documentation or display changes. For example, the raw SHA-256 of the submitted file is `4f8a152b8287d5040155bb4539513c8ffae13f736760c8fd31c64450e969ee73`.

Run the focused tests with `pytest -q tests/test_constructed_*.py tests/test_orion_constructed*.py`. They cover alternative input counts, nonunit time, protected background constraints, absent or unmatched evidence, ranking and probability calculations, rejection of changed inputs, held-out leakage attempts, report rendering and receipt verification.
