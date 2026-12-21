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
