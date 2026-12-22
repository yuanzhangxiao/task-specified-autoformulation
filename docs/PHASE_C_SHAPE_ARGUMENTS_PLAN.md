# Selecting arguments for proposed operations

This is a prospective, synthetic development experiment. No benchmark split is opened.
The question is whether training trajectories can guide the allocation of six
nonlinear fitting slots when a proposer supplies only operations.

## Data and order

* Use 24 independent blocks of four new differential equations. Within a block,
  match the input schedules, initial conditions, parent dynamics, outer operation
  and parameter draws. Change the inner argument across weighted sums, polynomial
  interactions, attenuated ratios and compositions withheld from the argument menu.
  Use eight outer operations balanced across blocks and scale the omitted effects to
  the same reference RMS. The evaluator owns the generating expressions.
* Each case supplies ten training events and the affine parent with known decay.
  Noisy outputs, unobserved drivers and errors in this parent are outside the main
  experiment. Use only observations to form messages and choose arguments.
  A fixed preprocessing step maps the two drivers to bounded coordinates.
* Ask GPT-OSS-20B for three expressions in a scalar placeholder T. Use three
  independently seeded requests per equation and average over requests, never
  select a request using its outcome. Reject unsupported mathematical syntax.
  Record failed proposals and charge their slots. Log and cache each call.
* Lock all candidate assignments before starting nonlinear optimization. Lock
  all training selections before generating 24 fresh events per case. Report
  the independently supplied true operation and full expression as post-selection
  diagnostics only. Confirm representative forecasts by independent integration.

## Ranking and comparisons

For a scalar affine parent, compute the observed interval change after accounting
for decay. Project away the intercept and input levels, both in the response and
in the proposed nonlinear column. Rank each argument by the largest squared
partial correlation across a fixed grid of scales and directions. This is a cheap
linear projection at trial shapes. It requires no continuous optimization or
per-candidate trajectory simulation. It provides a preference, never a certificate
of incompatibility. Do not use the winning probes to initialize the fitter.

The menu contains the five monomials X, Y, X², Y², XY, their ten two-term
combinations, a sum with a product and two orientations of a ratio with squared
denominator input. Each term can have a signed coefficient. An operation may
use one additional shape coefficient within the three-parameter limit.

Each policy receives the same initial 48 columns, six new candidate slots,
the same per-slot nonlinear evaluation cap and the same joint selection of
at most three terms. Reuse identical fits across policies and charge each policy
as if run separately. Report screening and proposal costs separately.

1. Compare **20B with shape ranking** against the same suggestions with fixed
   arguments (weighted sum and product) and with two uniform distinct legal
   arguments. Keep the best two ranked arguments per operation in the shape arm.
2. Repeat shape and fixed selection for the same three predetermined operations
   used in the previous study. Also pool the top argument of each predetermined
   and each proposed operation, for a total of six candidates.
3. Give the shape selector the 20B suggestions from other blocks. Average over
   three prespecified random block derangements with within-block permutations.
   This tests the value of matching suggestions to cases, beyond the availability
   of the proposed mathematics.
4. Include the starting library alone as a reference.

Primary outcome is mean normalized squared whole-event forecast error on fresh
schedules. Compare paired means over the 24 blocks. Report medians, failures,
and practical differences exceeding both 0.0001 and 5% of the smaller error.
Assess exact argument recovery only on representable cases, with input order
and free scaling accounted for. A small error does not prove mechanistic identity.
Disclose failures of the domain checks and avoid silently dropping failed cases.
