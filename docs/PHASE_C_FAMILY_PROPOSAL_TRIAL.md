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
python -m scripts.curve_families.joint --screen "$S" --public "$PUBLIC" --root "$A/joint-fixed" --mode fixed
python -m scripts.curve_families.joint --screen "$S" --public "$PUBLIC" --root "$A/joint-generated" --mode generated
for mode in fixed generated; do
  python -m scripts.curve_families.compete --screen "$S" --public "$PUBLIC" --source "$A/joint-$mode" --root "$A/compete-$mode"
  python -m scripts.curve_families.interventions --screen "$S" --public "$PUBLIC" --output "$A" --mode "$mode"
done
python -m scripts.curve_families.trial --source "$FAMILY" --screen "$S" --output "$A"
~~~

Set `FAMILY` to the scalar study directory, `S` to the equation-choice
directory and `A` to a new directory for this analysis. `PUBLIC` points
to the corresponding public training release. The joint study verifies
both the accepted and rejected steps on the isolated menus. In the report,
the probes use the same initial set of independent coordinates for the
two expressions in each comparison. A shape counts as proportional if
the least-squares residual norm divided by the proposed shape's norm
is at most `1e-10`. Shapes with norm at most `1e-13` are reported separately.
The report and its numerical source are written to `$A/report/`.

These are small, dependent samples with a single generation seed. All
benchmark comparisons concern fitting the available training trajectories.
No result from this experiment estimates validation or test performance.

## Exploratory follow-up on when to stop

The fixed controls exposed a confound. A wider library can make at least
one single-term change feasible. The earlier rule then skips pairs, even
if a pair using the original vocabulary would do better. The following
diagnostic was added **after** inspecting those control results, keeping
the original experiment available.

Use the original one-term nomination, including its ranking on omitted
training events and the projection of its gain onto the admissible interval.
Now compare it with the best available pair from the existing paired search
before any nonlinear trials. Let \(r\) be the stacked observation minus
prediction, with the same time and output weights as the training loss.
Let \(v_i\) denote the weighted forecast derivative with respect to gain
\(i\) and \(p_i\) its effect on the intervention difference at the observed
peak. A candidate whose predicted change is \(d\) has estimated reduction

\[
    \Delta(d) = (2r-d)^\top d / N
\]

for \(N\) training events. For a single term, use \(d=g_iv_i\).
For a pair, use \(d=g(p_jv_i-p_iv_j)/\sqrt{p_i^2+p_j^2}\).
The pair preserves the peak difference to first order. With multiple
protected peaks, keep this direction only if it preserves all of them.
The search considers pairs where both gains participate and at least
one protected peak has nonzero sensitivity. It leaves higher-dimensional
null spaces and more general two-gain changes unexplored.

Along each retained direction, compute the least-squares gain and clip
it to the intersection of intervals protecting the response RMSEs.
This is optimal on that line in the linear approximation since the loss
is quadratic and every interval contains zero. Prefer the single if the
two scores tie. Only the selected direction gets three nonlinear trials,
at full, half and quarter steps. A failed trial cannot unlock a second
rollout budget. Screening pairs still costs extra computation. With \(m\)
bindings and \(L\) weighted observations, direct screening takes at most
\(O(m^2 L)\) work for a fixed number of protected responses.

### What happened on the original T2-easy training events?

| Fixed wide library | Overall NMSE | Insulin NMSE | Disposal NMSE | Insulin difference at minute 44 | Difference RMSE |
|---|---:|---:|---:|---:|---:|
| Starting equations | 0.01211849 | 0.020561 | 0.008678 | 15.83982 | 0.44551 |
| Stop at the feasible single | 0.01208298 | 0.020261 | 0.008871 | 15.87561 | 0.43949 |
| Compare one term and a pair | 0.01150341 | 0.019172 | 0.008221 | 15.83982 | 0.44491 |

Glucose NMSE stayed at 0.007117. The measured difference was 15.99219
pmol/L. The single term fits the intervention difference more closely.
The pair reduced total training NMSE by 5.08% from the starting model
while preserving the earlier response. It lowered event error on 11 of
16 schedules and tied on five. One schedule, `train_005`, accounts for
71.7% of the net gain. This concentration makes independent evaluation
important. The second coupled case had no adequate mandatory response
to preserve, so the comparison did not run there.

The chosen change to the insulin rate uses the existing meal memory
\(M\) and glucose \(G_p\). With \(x=\tanh(M/3.20857)\) and
\(y=\tanh((G_p-172.58334)/222.70107)\), it adds

\[
    14.09789 x^2 y - 3.53589 x\tanh(y).
\]

The search examined 61,425 pairs of 351 bindings. The estimated reductions
were 0.000034 for the nominated single and 0.001404 for the leading pair.
The full and half steps lowered overall error further but exceeded the
allowed disposal errors in individual events. Only the quarter step
passed. The reported equations were replayed with all target readings
after the start masked. This is a local revision using existing variables.
It does not establish a unique biological mechanism.
