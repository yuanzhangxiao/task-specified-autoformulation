# Latent-state hypotheses in the graph search

24 December 2026. Development study after the December freeze. The T2 results
from the freeze have already been seen. Keep the frozen method unchanged,
including the reviewed formal readings, and keep the official test closed.

## Questions

1. Given only the public document and its declared channels, can the language
   model propose a quantity, a driver, an immediate recipient, a direction
   and a testable consequence? Does constraining JSON help?
2. Which proposals recover an existing route? Which supply an additional
   one-state hypothesis? Can any additional hypothesis earn its place by
   predicting training data while preserving earlier successes?
3. At equal additional fitting capacity, how does using those proposals
   compare with spending every slot on a numerical search? Also show the
   result before falling back to the original model.

## Fixed inputs and comparisons

Use all eight T2 presentations, with all 16 training events per presentation.
Collapse identical public text before generation. Never share physical labels
between named and anonymous documents. The study is paired. The presentations
share numerical panels, so count neither prompts nor events as independent
replicates of discovery.

Use five seeds per document, GPT-OSS-20B and Qwen3.8-27B. For each seed run
the same messages with and without a constrained decoder, 4,096 completion
tokens each at temperature 0.7, low reasoning effort. Use the guided
responses in the numerical experiment. Reserve the plain responses for
measuring how much output guidance helps. Do not retry bad answers. The
wording of an LLM explanation and its assertion of necessity have no
authority to create a requirement.

## Graph experiment

Begin with each verified frozen recommendation. This tests adding an
optional state at the graph revision step. It does not retrospectively
attribute the initial construction to an LLM. Count a driver already
feeding a target through a single hidden state separately. Repeated names,
seeds or rationales cannot multiply graph slots. Check both legs of an
existing link for direction before associating it with a hypothesis.
Report indirect paths separately from this local match.

Enumerate a single extra response state driven by a public signal or by a
simulated target. A signal must vary and be permitted. Use a stable first
order filter with causal initialization and a signed gain. The deterministic
code selects rates, scaling and coefficients. Check the graph against the
public constraints before admitting an extension. Use no simulator
equations, individual task names, selected events or fitted outcomes in
generating the proposals.

Rank edits from training responses. The deterministic control has up to
four additional fit slots. For each LLM use a hybrid with two slots reserved
for the highest ranked compatible proposals and fill the rest by the same
deterministic ranking, skipping duplicates. Include a proposals-only control
using up to four compatible proposals. In all arms, permit up to 36 optimizer
evaluations per fit. Cache an identical fit once and charge its full work
to every arm using it. Report actual counts. All three arms share the
verified frozen prefix. The unextended reference has no additional cost.

The protected choice retains the original unless a candidate has an active
graph, stable improvement on two grids, valid domains, and preserves the
frozen intervention and shape protections. Among admissible additions within
the original simplicity margin of the best, prefer a proposed explanation
in the hybrid arm. Show a separate diagnostic with the numerically best
executable nominated addition even when it fails protection. This diagnostic
cannot alter the recommendation.

## Evaluation

Commit training choices before issuing predictions. Use only permitted
initial values, control and auxiliary schedules when forecasting. Save the
predictions before reading validation outcomes. Score post-initial errors
with the frozen training scales and equal event and target weights.
Show scores by presentation, by output, and averaged over the eight.
Flag a pair outside the practical band if its absolute NMSE gap exceeds
max(0.0001, 0.05 times the smaller NMSE). This borrows the frozen
simplicity margin for a descriptive comparison. It is neither a scientific
tolerance nor a statistical equivalence test. Report substitutions of the
parent separately, including exact ties by fallback. Report material
output losses even when the aggregate is close.

A matching graph or forecast is evidence of compatibility. Meaning,
uniqueness and biological recovery each require additional evidence.

### Implementation check before comparing LLM replies

Keep an existing warning with an empty alternative set under *conditional
exact interpolation* visible in the report. No graph edit can remove such
a discrepancy between two observations with identical permitted histories.
This is consistent with the frozen approximate forecaster. An early test of
the new adapter incorrectly treated this warning as a block on all graph
edits. Reject unsatisfied nonempty clauses and hard error bounds. An edit
cannot absolve an existing scientific warning by improving NMSE.

### Details fixed before inspecting reply contents

Fit only the two new parameters with the original coefficient vector locked.
The response starts at the median of simulated training starts, or the
declared neutral origin if one is locked. Scale by the largest absolute
training excursion about that origin. Screen both signs on nine logarithmic
time scales from the largest sample spacing to the median event duration.
Keep the strongest positive projected improvement for each sign. Give one
slot per distinct directed pair in an arm. Refine the signed gain (up to
four times its initial magnitude) and log response time by joint rollout.
Evaluate the optimizer's best point and the same time scale at half and
quarter gain. Record each protection failure. The diagnostic takes the
lowest training NMSE among executable nominated checkpoints. It uses the
same stability and domain checks for issuing predictions.

For an independent check of what the language model supplied, tabulate
signed nominations before completion against the formal response roles.
A delayed removal with a measured removal rate has an increasing path to
the rate. With no measured rate a reduced representation gives a decreasing
path to the affected stock. A general path requires no specific sign or
memory. A path is weaker than a specific immediate dependency. Report
these as role matches rather than evidence of physical identity. Count
assertions of necessity beyond those stated roles separately. Check both
named and anonymous text, keeping individual replies as well as their union.
