# Running probabilistic specification assessment

[Method and assumptions](PHASE_C_PROBABILITY_METHOD.md) · [Results](PHASE_C_PROBABILITY_RESULTS.md) · [Committed hashes](PHASE_C_PROBABILITY_RECEIPT.md)

## Choose the information boundary first

* If the question emerged **during construction**, lock the question and all settings before seeing panel B. Use the independent-panel command below. An assessment panel already used for model revision cannot confirm that revision.
* If the question, intervention schedules, prior and rule can be fixed **before any measurement**, use the registered command. Choose `reserve` for the reference test with a small allocation for registered evidence, or `likelihood` for the pure likelihood-ratio rule. Use the same choice throughout. Each choice binds a separate plan. Do not try all three and adopt the most decisive result.
* A digest enforces reproducibility within the recorded workflow. It cannot establish that an investigator never saw the data outside the program. Record the digest externally before accessing the next response file. Plan family-wide error control separately if investigating several inputs.

Use the project environment from the repository root. The commands below use Python 3.12 and `jq`. All studies run on CPU.

~~~bash
source .venv/bin/activate
export PYTHONPATH=src:. PYTHONHASHSEED=0 PYTHONDONTWRITEBYTECODE=1
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
export NUMEXPR_NUM_THREADS=1 MPLBACKEND=Agg
D=output/probability-reproduction
mkdir -p "$D"
python -m scripts.probability_challenge.example --folder "$D/circuit"
~~~

The example writes `design.json` without observations, separate `a.json` and `b.json`, a combined `public.json` for questions asked after A, and `readings.json` for the five interpretations of the same evidence. Its inputs are generated locally for a smoke test.

### Registered question

~~~bash
S="$D/circuit"
M=scripts.probabilistic_assessment.registered
R="$D/registered"
python -m "$M" register --rule reserve --design "$S/design.json" --root "$R" > "$D/design-lock.json"
L=$(jq -r .registered "$D/design-lock.json")
python -m "$M" issue --rule reserve --design "$S/design.json" --root "$R" --registered "$L" --training "$S/a.json" > "$D/forecast-lock.json"
I=$(jq -r .issued "$D/forecast-lock.json")
python -m "$M" assess --rule reserve --design "$S/design.json" --root "$R" --registered "$L" --training "$S/a.json" --issued "$I" --outcomes "$S/b.json"
~~~

The design uses the [public experiment schema](PHASE_C_CONSTRUCTED_REPLAY.md#apply-the-method-to-a-new-problem) with `experiment.a.y` removed. Both data files have exactly one field `y` indexed by event and time, including the exact start. Inputs use event, input, time order. Specify a common increasing clock, right-continuous held levels, identical initial inputs, reproducible common preparation, exact starts and a known positive SD of independent Gaussian output errors after the start. No interpolation of unreported input edges, tolerance matching, estimated noise, time correlation, censoring or model-discrepancy adjustment is performed. The sole target is `y` and supplied fields are `x0`, `x1`, etc. Set the tested input by zero-based position. The background must omit the assertion being tested.

Add a top-level `prior` object. For instance, the circuit uses `{"masses":[0.3333333333333333,0.3333333333333333,0.3333333333333333],"scale":0.1,"delta":0.04}`. Masses are positive and sum to one in order N, C, H. The prior RMS scale and the minimum interesting response are distinct numbers in output units. Choose them from scientific or instrument considerations independently of the measurements being scored.

The registration reports numbers of contrasts and the probability of obtaining a strictly positive size lower bound on B **if the true RMS equals the specified threshold**. It does not estimate power to claim that the response exceeds that threshold. No available contrast gives a null field. Inspect `assessment.json` in the result directory for actions, prior-dependent probabilities, simultaneous size intervals, the strongest illustrative pair per block on B and model warnings. Selected individual examples are descriptive. A graph warning cannot by itself refute a specification.

### Question suggested by training

~~~bash
M=scripts.probabilistic_assessment
R="$D/independent"
python -m "$M" issue --public "$S/public.json" --root "$R" > "$D/independent-lock.json"
I=$(jq -r .issued "$D/independent-lock.json")
python -m "$M" assess --public "$S/public.json" --root "$R" --issued "$I" --outcomes "$S/b.json"
~~~

Here `public.json` includes the training responses. The primary probability uses B only for evidence. The stored `with_training` comparator, if available, is a research diagnostic. It is unsuitable for confirming a question chosen using A.

## Recreate the ordered studies

These are separate internally generated simulations. No official data, user credentials, external service or GPU is required. Each stage checks its predecessor, reuses exact cached records and rejects conflicting outputs. Resume the same command with the same files. Changes to code or settings require a new root. Do not delete an unfavorable run. The reference used Python 3.12.16, NumPy 2.3.5, SciPy 1.16.3, pandas 2.3.3, Pydantic 2.12.5 and CasADi 3.7.2. Content and software identities bind the recorded hashes to that environment. Last-bit differences on other platforms can change file hashes. The count and score tables are the portable checks.

**Study 1.** The separation below makes the ordering explicit. In a prospective experiment, stop at the designated receipts and record them before advancing.

~~~bash
P="$D/panel"
R="$D/fresh"
G=scripts.probability_challenge.release
T=scripts.probabilistic_assessment.study
python -m "$G" design --folder "$P" > "$D/generation.json"
M=$(jq -r .manifest "$D/generation.json")
H=$(jq -r .protocol "$D/generation.json")
python -m "$T" issue --root "$R" --folder "$P" --workers 5 --digest "$M" > "$D/issue.json"
F=$(jq -r .bank "$D/issue.json")
python -m "$G" measure --folder "$P" --root "$R" --protocol "$H" --bank "$F" > "$D/release-b.json"
B=$(jq -r .outcomes "$D/release-b.json")
python -m "$T" assess --root "$R" --folder "$P" --workers 5 --digest "$M" --bank "$F" --outcomes "$B" > "$D/decisions.json"
V=$(jq -r .results "$D/decisions.json")
python -m "$G" label --folder "$P" --root "$R" --protocol "$H" --bank "$F" --results "$V" > "$D/release-labels.json"
python -m scripts.probability_challenge.score --root "$R" --folder "$P" --output "$D/report" --receipt "$(jq -r .release "$D/release-labels.json")" > "$D/score1.json"
python -m scripts.probability_challenge.calibration --output "$D/prior"
~~~

**Study 2.** The power calculation is a post-score simulator audit. It consumes information that the estimator must never receive.

~~~bash
M=scripts.probability_challenge.confirm
R="$D/confirm"
python -m "$M" design --folder "$R" > "$D/c0.json"
python -m "$M" issue --folder "$R" --workers 5 --previous "$(jq -r .digest "$D/c0.json")" > "$D/c1.json"
python -m "$M" assess --folder "$R" --workers 5 --previous "$(jq -r .digest "$D/c1.json")" > "$D/c2.json"
python -m "$M" score --folder "$R" --workers 5 --previous "$(jq -r .digest "$D/c2.json")" > "$D/c3.json"
python -m scripts.probability_challenge.limits --folder "$R" --receipt "$(jq -r .digest "$D/c3.json")" --output "$D/oracle"
~~~

**Study 3.** A fresh draw from the second study’s population. Both registered actions have exactly the same probabilities and fitted models.

~~~bash
M=scripts.probability_challenge.final_panel
R="$D/last"
python -m "$M" issue --folder "$R" --workers 5 > "$D/f1.json"
python -m "$M" assess --folder "$R" --workers 5 --previous "$(jq -r .issue "$D/f1.json")" > "$D/f2.json"
python -m "$M" score --folder "$R" --workers 5 --previous "$(jq -r .assess "$D/f2.json")" > "$D/f3.json"
~~~

**After scoring.** Repeat only the measurement error on the final no-effect cases as a diagnostic. The report verifies the three score receipts and the post-score audit before reading the case table.

~~~bash
python -m scripts.probability_challenge.null_check --folder "$D/last" --receipt "$(jq -r .score "$D/f3.json")" --output "$D/noise-audit" --workers 5 > "$D/noise.json"
python -m scripts.probability_challenge.report --root "$D" --first "$(jq -r .commitment "$D/score1.json")" --second "$(jq -r .digest "$D/c3.json")" --third "$(jq -r .score "$D/f3.json")" --audit "$(jq -r .summary "$D/noise.json")"
~~~

Open `REPORT.html` in the reproduction directory. Its threshold controls are for interpretation after scoring. The summaries and case tables are in `report/`, `confirm/scores/` and `last/`. For regression checks run `pytest -q tests/test_probability_*.py`. Source for constructing the estimators lives in `scripts/probabilistic_assessment/`. Private simulation, keys and scoring live in `scripts/probability_challenge/`. The estimator never imports the latter package.
