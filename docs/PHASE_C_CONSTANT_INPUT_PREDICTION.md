# When a missing input effect does and does not matter

20 December 2026 · Conditional extension of the [interpretation check](PHASE_C_GRAPH_BINDINGS.md)

The earlier check withheld the new graph from a complete group if a
required command was constant during fitting. That is appropriate for a
question about its effect, but it can also withhold useful forecasts on
inputs where the effect makes no difference. The training and omission
results for these tasks were known when devising this follow-up.

## Rule

1. Run the unchanged role and graph decisions. Consider only cases refused
   for missing variation after the assignment check. Require exactly one
   such input. Keep every interpretation open. Fit the projected graph
   without using omitted answers.
2. Take its protected training choice. Require the usual training gates,
   sampled domain checks, no forbidden edges, and an exact constant at
   every knot. Require an empty external port for the constant input.
3. Enumerate the existing one-edge completions that add
   \(a(u-c)\) to one equation, propagating the new rate into dependent
   terms. Here \(c\) is the input's fitting value. Use the same
   [fixed positive and negative gains](PHASE_C_UNEXCITED_PATHS.md).
   Require different gains that meet *all* interpretations. Independently
   simulate the extreme and smallest magnitudes to check the invariance.
   Never pick a gain from observed performance.
4. Freeze the family before issuing any forecasts. For a new request with
   the same constant at every knot, issue the common prediction and make
   its conditional status explicit. Use the earlier numerical prediction
   on a changed input, flag it as outside this guarantee, and report the
   alternatives without choosing one. Keep scientific judgement open in
   either case. If no admissible family exists, keep the earlier result.
5. Check all eight earlier groups under changed notation. Score once on
   the sealed forecasts. Report the change both overall and separately
   for requests that leave the input unchanged or activate it. Do not
   exclude a request or infer a mechanism from a low error.

## Scope

At fixed initial conditions on one request, if \(u=c\) throughout, then
all these graphs have the same reduced vector field on the supplied
input. ODE uniqueness suffices for trajectory agreement. The theorem
applies to the chosen family and the prescribed continuous interpolation.
A request with a different starting level of **another** variable can
still meet the theorem, provided all graphs use the same initial values
for that request. A common prediction is not a claim of accuracy, nor
does it establish agreement with arbitrary other mechanisms.


## Results

Across the two masked public tasks, 24 of 32 requests already had a
selected graph after checking all input assignments. Two fitting groups
had a constant input. In each, connecting it to either of two outputs
gave 26 admitted gains per output, 13 positive and 13 negative. Those
52 sampled models had the same predictions on all fitting events.
This count concerns sampled completions of one fitted system. Many more
values may be possible.

In each of the two remaining groups, three of four requests retained
the constant input and one changed it. The common prediction helped
on all six applicable requests. All 32 predictions, including the two
flagged ones, enter the mean.

| Masked training packet | Previous masked comparison | Conditional comparison | Original names |
|---|---:|---:|---:|
| Canonical | .026367 | .010517 | .005755 |
| Perturbed | .038740 | .014430 | .012182 |

For example, on canonical event 006 the score changed from .12326 to
.00234. Event 015 is the only one with an active second input. The
earlier masked numerical reference remains at .07928 there, with the
effect labeled unidentified. The selection uses the observed input
schedule and the fixed training rule. It never uses the target response
to choose an interpretation or coefficient. A strong baseline with the
original words does not resolve the missing training variation.

## Reproduction

Using the [changed-notation omission study](PHASE_C_GRAPH_BINDINGS.md)
as `PRIOR`, pass the same public directories as before. Use a separate
working directory `OUT` for this comparison.

~~~bash
python -m scripts.graph_rename.conditional --workers 2 --root "$OUT" \
  --source "$PRIOR" "$P1" "$P2"
~~~

For another task, start from a single model built by
`scripts.graph_choice fit --check-bindings`. The following are the public
fit and prediction operations. `requests` is a list of input-only records.
Here `prior` and `out` are separate paths. The earlier model is read-only.

~~~python
from scripts.graph_choice import conditional

decision = conditional.review(out, prior)
issued = conditional.predict(out, prior, requests)
~~~

The decision binds the prior and the new family. Forecast records carry
the earlier method and the exact reason for using it or the common
prediction. A new solver failure or sampled bound warning retains the
earlier numerical answer. Rerun with identical arguments to resume.
