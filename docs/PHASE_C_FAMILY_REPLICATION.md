# Do the same proposed equations help on new input schedules?

This follow-up uses the four [controlled simulations](PHASE_C_FAMILY_EXPANSION.md).
We specified it after inspecting the original deterministic controls and
before collecting any of the 17 new GPT-OSS-20B replies. The original
[proposal trial](PHASE_C_FAMILY_PROPOSAL_TRIAL.md) remains separate.

## Design

Reuse each of the four anonymous requests once. Hold each proposed set
of shapes fixed for its system, including missing or invalid proposals.
Fit each system on 12 new sets of ten training schedules. For replication
\(j=0,\ldots,11\), use simulation seed \(6100+2j\) for training and
\(6101+2j\) for six new schedules. The same schedule draws apply to all
four systems. Every fit begins with the affine gains re-estimated on the
new training set and the original shared decay rate. The algorithm
can bind different arguments and select different equations in each
replication. The 20B request used only the original ten training
schedules at seed 107.

| Menu | Shape choices |
|---|---|
| Starter | \(X\) and \(XY\) |
| Three fixed additions | Starter and three one-argument curves |
| Same number of arguments | Starter and one fixed substitute per usable proposal, matching arity in order |
| Proposed | Starter and up to three 20B shapes |
| Wide | The existing ten-family menu |
| Combined | Wide and the same proposals |
| Known forms | Starter and the three previously supplied shapes, including both nonlinear generating forms |

Keep the same three visits, two starts per visit and 100 evaluations per
start. The known forms show what this search can attain with the correct
vocabulary available. They are kept out of all other menus and the 20B
requests. If no usable form is proposed, follow the original protocol of
keeping the starting fit for both proposal arms and the matching arity arm.
Log that outcome separately. Score all selected equations only after all
training decisions are frozen. Use the training output standard deviation
for normalization and the original rollout scorer. The only future data
are freshly simulated. No benchmark validation or test data enter.

## Comparisons

Report per-system mean NMSE on the new schedules, individual paired
win, tie and loss counts at absolute tolerance \(10^{-10}\), and actual
fit counts. Compare proposed to starter, three fixed and same arity.
Compare combined to wide. Keep the linear and product controls for
regressions. Emphasize the two systems whose generating dependence is
missing from the original menu. The 12 replications vary the data and
the downstream optimization. There is still only **one generated reply
per equation**. They cannot measure variability across proposer seeds.

As a separate check, evaluate [summary-based family selection](PHASE_C_FAMILY_INFORMATION.md)
on the initial step of the wide search. Report how often each summary
recovers the winning family and the average fraction of local improvement
retained. Retain the no-gain case separately. These diagnostics do not
choose the fitted equations. The cubic summary was proposed after
observing its utility on the original two nonlinear controls. Repeating
it on new schedules tests how much that finding depends on a particular
choice of inputs within these same mechanisms.

<!-- results -->

## Results on fresh simulated schedules

Each number is the mean of the 12 errors on fresh schedules. Each fit
used only its ten training schedules. The four original replies were
held fixed throughout. The linear case was already solved by the
starting model, so none of its 84 searches needed a nonlinear fit.

| System | Starter | Three fixed | Same arity | Starter + 20B | Wide | Wide + 20B | Known forms |
|---|---:|---:|---:|---:|---:|---:|---:|
| Linear | 1.05e-21 | 1.05e-21 | 1.05e-21 | 1.05e-21 | 1.05e-21 | 1.05e-21 | 1.05e-21 |
| Product | 6.21e-11 | 6.26e-11 | 6.26e-11 | 6.22e-11 | 4.41e-12 | 4.41e-12 | 6.19e-11 |
| Attenuation | 0.076580 | 0.073782 | 0.074491 | 0.074596 | 0.0000531 | 0.0000531 | 1.31e-12 |
| Oscillation | 0.137360 | 0.138193 | 0.138993 | 0.059068 | 0.011158 | 0.011158 | 4.78e-12 |
| Fitting starts, all four systems | 208 | 210 | 210 | 210 | 214 | 214 | 212 |

Counts below give lower, tied and higher errors on the same 12 draws.
The first three comparisons use starter plus 20B on the left.

| System | Against starter | Against three fixed | Against same arity | Wide + 20B against wide |
|---|---:|---:|---:|---:|
| Linear | 0 / 12 / 0 | 0 / 12 / 0 | 0 / 12 / 0 | 0 / 12 / 0 |
| Product | 0 / 12 / 0 | 0 / 12 / 0 | 0 / 12 / 0 | 0 / 12 / 0 |
| Attenuation | 5 / 2 / 5 | 2 / 3 / 7 | 2 / 3 / 7 | 0 / 12 / 0 |
| Oscillation | 11 / 0 / 1 | 11 / 0 / 1 | 11 / 0 / 1 | 0 / 12 / 0 |

In all 12 oscillation fits the first proposed addition was \(XY^2\),
with the two normalized inputs \(u,v\) in that order. This family was
also available as \(X^2Y\) by reversing the argument order in the wide
library. On draw 6120 the proposed addition reduced training NMSE from
0.0984 to 0.0911 while increasing fresh NMSE from 0.2431 to 0.2831.
The wide library first chose \(Y\exp(-X^2)\) with arguments \(v,u\)
at scale 3 on all 24 nonlinear fits for attenuation and oscillation.
The gap to the known forms shows the value of having a better function
available, even when a simpler one performs well. These repetitions
measure sensitivity to input schedules for two particular nonlinear
equations. They cannot tell us how often a new 20B call would help.

## What the training summaries revealed

Each cell gives the number of draws recovering the best first family
within tolerance, then the mean fraction of the best first-order loss
reduction retained. There was no appreciable reduction in the linear case.

| System | Separate bins | Signed scores | Both | Both plus cubic scores |
|---|---:|---:|---:|---:|
| Product | 4/12, 99.97% | 12/12, 100% | 12/12, 100% | 12/12, 100% |
| Attenuation | 3/12, 46.98% | 4/12, 57.47% | 8/12, 84.61% | 7/12, 96.99% |
| Oscillation | 8/12, 74.85% | 4/12, 56.36% | 6/12, 77.53% | 12/12, 100% |

The added cubic scores helped retain the size of the local gain on
both nonlinear systems. This diagnostic uses the candidate response
matrices and the complete residual for binding arguments. Whether a
proposer could use a textual summary as effectively remains open.

## Reproduction

After preparing the blind simulations and collecting the original
replies, use the directories from the [main trial](PHASE_C_FAMILY_PROPOSAL_TRIAL.md).
The simulated scores have digest prefix `7adae7178c25f667`.

~~~bash
for stage in controls generated score; do
  python -m scripts.curve_families.replicate "$stage" --source "$FAMILY/blind" --root "$A/replicate" --workers 2
done
python -m scripts.curve_families.information --source "$FAMILY" --root "$A/information-controls"
~~~
