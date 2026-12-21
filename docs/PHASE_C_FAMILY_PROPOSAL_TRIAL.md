# Do proposals for a particular equation help?

[Family search](PHASE_C_FAMILY_EXPANSION.md) · [Choosing an equation](PHASE_C_EQUATION_CHOICE.md) · [Proposal exchange](../scripts/curve_families/exchange.py)

## Analysis plan recorded before retrieving the replies

Use one cached GPT-OSS-20B reply per prompt. Each has three slots for
mathematical forms in dummy arguments. The algorithm assigns the arguments,
chooses a scale, fits the gains, and checks the complete trajectories. A
failed request or a reply with no usable form counts in the denominator.
No additional prompt can replace it. Keep the registered predictions intact.
Only the public training data may enter this experiment.

| Series | Questions | Requests | Input index SHA256 prefix |
|---|---|---:|---|
| Scalar | Does 20B improve on existing expansion rules? | 11 | `ed96f6b614ee82f1` |
| Simulated | Can the method find a dependence outside the wider library? | 4 | `57715ab369966129` |
| Coupled | Can an automatically targeted change preserve a rare response? | 2 | `4724e541ac752efc` |

### Scalar equations

Compare adding up to three proposed forms to the starter library against
adding the three fixed forms, and against leaving the starter library
unchanged. Compare the wide library plus proposals against the wide library.
Keep the earlier three visits, two fitting starts per visit and at most 100
objective evaluations per start. Report actual numbers of bound expressions
screened and fits used. These caps match expensive fitting work. They leave
the cost of enumerating arguments and generating suggestions visible.

Compare mean whole-event training NMSE and paired wins, ties and losses.
Weight the 11 variants equally and separately weight each of the six
distinct sets of numerical training trajectories equally. Group by exact
arrays with channel roles preserved, ignoring names. Treat absolute
differences up to `1e-10` as ties for the summary. Reproduce the retained
curves with post-start observations hidden and check a finer integration
mesh. Refit the shorter equation without the last retained addition as a
check on attribution to that addition.

Three diagnostic controls separate plausible explanations for a gain.

1. **Extra shapes or useful information in the prompt?** Cross every
   recipient with every reply, retaining the original matched fit on the
   diagonal. Transfer only the accepted placeholder expressions. Refit on
   the recipient's training data under the same caps. For each recipient,
   compare its own result with the average obtained from other numerical
   panels, giving each other panel the same weight. No transferred model
   can enter selection. A difference measures the value of matching the
   entire prompt to the task. It cannot isolate the value of residual
   summaries, scientific wording or the particular equation individually.
2. **Does the number of arguments matter?** For each valid proposal in
   order, substitute the first unused fixed shape of the same arity.
   In order, use `sin(X)`, `tanh(X)`, `exp(-X**2)` for one argument and
   those forms multiplied by `Y` for two arguments. Keep the two starter
   shapes in both arms. This controls the number of slots and their arity.
   Symmetries, unsafe scales and duplicates may still affect pool sizes.
   Check whether retained additions are distinguishable from a rescaled
   single member of the wide library on independent numerical inputs.
   Agreement on these inputs cannot establish mathematical equivalence.
3. **When should the algorithm ask?** Use the earlier full-system decision
   (`b1e1f7b7f9f59da4`). Use 20B plus starter where it requested expansion
   and the starter search elsewhere. Compare with asking for all 11.
   Count missed gains and avoided losses. This is a retrospective evaluation
   of a spending rule. All 11 calls are needed to observe both outcomes.

### Simulated systems and coupled equations

In the four controlled problems, fit all 16 combinations of problem and
reply before scoring on six new simulated schedules per problem. Compare
with starter, wide and a library containing the generating form. The
known-form control measures attainability. The generating equation and
new schedules stay out of the requests. These schedules are independent
of any benchmark validation or test set.

For the two additional equations selected by the full-system screen, keep
the existing separate procedure. Try one new coefficient, then protect
previously adequate responses during nomination, then try two coordinated
terms where the protection rule blocks all one-term directions. Inspect
both the intervention difference and aggregate training NMSE under actual
rollout. Report skipped checks and unresolved parents explicitly. These
trials keep other coefficients fixed and do not enter the scalar averages.

### Additional check with the old and new forms available together

The original coupled experiment isolates each source of terms. In a
practical expansion, the algorithm can reuse an old term alongside a new
one. As a separate diagnostic, use the same protected one-term procedure
and the same fallback to a pair on the union of the menus. Compare starter
plus proposals to starter plus three fixed shapes and to the matched
one- and two-argument control. Compare wide plus proposals to wide.
Keep the chosen equation, original coefficients and candidate step sizes
fixed. Check that the procedure reproduces the isolated fixed menus. A
change needs an actual rollout with no detected regression in a protected
response. Preserve any cases lacking an adequate response as unresolved.

### Reproduction

Follow the linked protocols through retrieval, generated fits and checks.
With the same environment and paths, run the exchange locally. Each cell
has a checkpoint. Repeating the command verifies and reuses completed fits.

~~~bash
python -m scripts.curve_families.exchange --source "$FAMILY" --root "$A/exchange" --workers 3
python -m scripts.curve_families.arity --source "$FAMILY" --root "$A/arity" --workers 3
python -m scripts.shape_screen.response --root "$S/proposed-response" --source "$S/source" --public "$PUBLIC" --archive "$S/suite" --checked "$S/proposed" --trials "$S/locations"
python -m scripts.curve_families.trial --source "$FAMILY" --screen "$S" --output "$A"
~~~

These are small, dependent samples with a single generation seed. All
benchmark comparisons concern fitting the available training trajectories.
No result from this experiment estimates validation or test performance.
