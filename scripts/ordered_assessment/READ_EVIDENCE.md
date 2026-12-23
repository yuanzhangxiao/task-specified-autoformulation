# Reading the Milestone 4 evidence

Open `REPORT.html` locally for plots and interactive comparisons or
`BRIEF.pdf` for a short account. Both work offline. Use
`docs/PHASE_C_ORDERED_RESULTS.md` for denominators, `docs/PHASE_C_ORDERED_ALGORITHM.tex`
for the two-page algorithm sheet, `docs/PHASE_C_ORDERED_THEORY.md`
for the exclusion and power results, `docs/PHASE_C_ORDERED_PRIOR.md`
for uncertain priors and `docs/PHASE_C_ORDERED_REPLAY.md` for reproduction
in the project checkout. Some Markdown source links refer to project files
outside this archive.

Each decision asks about one driver and target. N means no effect, C a
current-only effect and H a possible effect of history beyond the current
level. A decision code of 0 keeps N,C,H. Code 1 keeps C,H. Code 2 keeps H
only. Dropping the true class is an error. Keeping all three is unresolved.
The five wordings are different questions on one set of survivors.

## Included records

- `blind/` and `exchange/` contain the independent synthetic registrations,
  truth labels, protocol, packet manifests, anonymous input files, predictions,
  detailed decisions, sealed submissions and the two providers' score records.
  All answer keys are now disclosed. `public/` in these directories means
  public simulation packets. No actual benchmark trajectories are included.
- `evidence/first.csv` has one row for each of the 144 first-study systems.
  The `block` field identifies designs that must be treated together.
  `ordered` is the joint rule, `ordinary` drops the memory bonus,
  `energy` uses the sizes of differences and `posterior` is a threshold
  comparison. `p_N`, `p_C` and `p_H` are blank when withheld. Raw
  `conditional_p_*` values use the supplied model family. `p_family` is a
  residual test p-value, never a probability that the family is correct.
- `evidence/examples.json` contains time, differences between paired inputs,
  measured and clean outputs, A-fitted predictions, truth labels and the
  selected plotting events for every case. The statistical decision uses
  the full assessment panel. Array indices in the JSON start at zero.
- `evidence/second.csv` has 192 blocks under five paired noise laws (960 rows).
  `permutation` exchanges whole events, `separate` omits the memory bonus,
  `point` uses fitted means and `diagonal` assumes independent Gaussian noise.
  `exchangeable` labels the generating condition for scoring only.
- `evidence/simulation.csv.gz` holds 97,200 rows across nine scenarios,
  three fitted families and 3,600 systems per cell. Pair the three methods
  on `scenario` and `within_scenario`. Known and ignored correlation also
  share the same responses.
- `evidence/stress.csv.gz` has 14,400 rows, with each system measured four
  ways. The `biased` condition violates the observation assumptions.
- `evidence/prior.csv.gz` has 18,000 rows from 3,600 systems at five scales.
  Here `survive` is the conservative posterior set and may be any nonempty
  subset. The columns `lower_*` and `upper_*` are separate probability
  bounds, so each side need not sum to one. `unit_*`, `mixture_*`
  and `oracle_*` are comparison vectors. The last uses the generating
  scale and is available only in simulation.
- `evidence/designs.csv` summarizes the training schedules for 72 input
  and output queries across 28 variants. Deduplicate by `panel` at the
  variant level before aggregating the 16 numerical panels.
- `evidence/summary.json` contains the detailed aggregate tables, paired
  comparisons and numerical diagnostics. `plan.json` binds source and runtime.

Run `python3 verify.py EVIDENCE.zip` with the unmodified ZIP path and
`brief.py` next to `verify.py` to recount from the released tables.
No third-party packages are needed for this command. The independently
recorded scientific evidence identity is
`6b5a0c9f2d2ebcc079c17f3d308422b2a6bd6b49d3e7461d7cfa853792a7cc33`.
`SHA256SUMS` lists every other member in the ZIP.
