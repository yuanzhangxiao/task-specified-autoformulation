# Open mathematical proposals

Open REPORT.html in a browser. All data and charts are embedded. Each of
72 synthetic equations has ten training schedules and 24 new schedules.
The primary result averages three single-call decisions per law. The
additional requested-novelty comparison uses only the third draw and its
matched alternate prompt. No benchmark test data are included.

## Files

* **summary.json** includes per-category results, paired differences,
  uncertainty, ablations, operator use, time and fit counts.
* **fits.csv** contains per-draw training error, forecast NMSE, and rate
  errors. The group names weights, composition and operation correspond to
  the three tasks in the plan. All indices start at zero.
* **events.csv** links each schedule-level NMSE to a forecast series.
  Missing forecasts have a failure status. **forecasts.npz** contains
  double-precision curves. Load with numpy.load and allow_pickle=False.
  For case-000 the arrays case-000_time and case-000_observed give time
  and the 24 observed trajectories. The arrays case-000_u and case-000_v
  hold the two inputs. For curve p2 read case-000_p2. Models with identical
  stored parameters can share an array. The first point is supplied and
  omitted from loss.
* **models.json** contains truth, training evidence, the selected models,
  nominal and refined grid scores, plus the supplied-family control.
  With b denoting beta, evaluate b[0]+b[1]u+b[2]v-0.45y. Add the term list
  in order, with gains b[3:] and the saved offsets. Bind X and Y to tanh
  of their indicated raw arguments, multiply each coordinate by its scale,
  and assign theta to the parameters present in alphabetical A,B,C order.
  Subtract the stored center from each term before applying its gain.
  These formula strings are untrusted data. Use the mathematical reader
  in scripts/open_expansion/formula.py for evaluation.
* **formulas.json** records individual suggestions and any parsing or
  numerical failures. **calls.csv** contains call statistics and measured
  CPU and model service times. **prompt_pairs.csv** gives the matched
  supplementary comparison. No raw provider responses are included.
* The protocol notes specify the design, numerical correction and
  secondary checks. **notation.json** contains the notation sensitivity
  analysis. The separate **domain.json** records the training divisor
  check and **arguments.json** records the fitted-argument replay, when
  included. The original estimates always remain in the package.
  The study note has the substantive interpretation and run identifiers.
  MANIFEST.sha256 verifies all enclosed files except itself.

## Method keys

The common model uses the 48 starter columns. Deterministic, 20b and
combined each add up to six profiles. Time gives deterministic search
the measured model-service opportunity. Full completes its 25 blocks.
Registry allows every implemented unary operator within the measured
allowance. The suffix _old masks extended operations in the same replies.
It retains continuous coefficients and decimal constants. The prefix
requested_ uses the extra diversity instruction. The supplied family is
an evaluation-only positive control. It is never eligible for selection.

For the post-hoc denominator check, replace an affected method with
its guarded_ row where present and leave unaffected rows as they were.
The arguments and requested_arguments curves use the extra replay.
All such curves have event records. The primary fits.csv records only
the original three-draw decisions and their original controls.

The fitting implementation applies to linearly filtered scalar outputs.
This experiment does not establish performance on arbitrary coupled or
latent dynamical systems.
