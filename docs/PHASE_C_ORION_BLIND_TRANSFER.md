# Independent scoring of the portable release

December 19, 2026

**The frozen second release issued valid numerical forecasts on all 24 omitted events across six new synthetic systems.** There were no abstentions or failed forecasts. Two of the six systems carried warnings, covering eight forecasts. Mean NMSE was 0.000380 and the worst event NMSE was 0.00386. These results assess numerical prediction under the specified interventions. They do not identify the governing equations, prove coefficient uniqueness or demonstrate robustness to measurement noise.

## Design and separation

An independent evaluator prepared two disjoint sets of deterministic synthetic systems. Each challenge had six public text specifications, 12 public training events per system and four omitted events per system. Neither challenge used official validation or test data. The evaluator chose the systems independently, checked the public grammar and schema, and did not construct candidate equations or tune the systems to the constructor. The generating equations and omitted readings remain private.

The second evaluator protocol was sealed before the [second release](PHASE_C_GRAPH_TRANSFER_PROTOCOL.md) was frozen. A second generation reproduced the same protocol and data commitments. Independent numerical integrations agreed within 1.4e-10 in the supplied output units. Each input was held at its left value until the next sample. Initial targets were measured exactly. The questions covered an increase in amplitude, a schedule shift, a closely spaced split pulse and a new combination with a changed initial condition.

The forecast producer froze the six decisions before submitting one prediction file. The evaluator verified the protocol hash, release code and environment identities, public input hashes, exact training IDs, disjoint prediction IDs, case decisions, sealed exports and the prediction receipt. Replaying the committed exports on prediction inputs alone reproduced all 24 submitted arrays exactly. No refitting, alternate hypotheses or winner selection took place during evaluation.

## Scoring

For each channel, compute the population variance over every time sample pooled across the 12 public training events. Divide the corresponding event mean squared error by that variance. Average channels equally within each event, then events equally within each case. Include time zero, which differs from the Phase C development-panel convention. A wrong initial reading beyond the fixed tolerance or a violation of a declared positive domain counts as a failed forecast. An incomplete case has no complete-case mean. The evaluator independently recomputed the scores with a second implementation based on population variances and checked every case mean and maximum to relative tolerance 1e-12.

| System | Forecasts | Abstained | Failed | Warnings | Mean NMSE | Worst event NMSE |
|---|---:|---:|---:|---:|---:|---:|
| cobalt | 4/4 | 0 | 0 | 0 | 5.3371e-19 | 1.0808e-18 |
| heron | 4/4 | 0 | 0 | 4 | 5.5529e-21 | 1.7461e-20 |
| moraine | 4/4 | 0 | 0 | 4 | 0.00133414 | 0.00385884 |
| rill | 4/4 | 0 | 0 | 0 | 2.1086e-20 | 2.8910e-20 |
| umber | 4/4 | 0 | 0 | 0 | 9.7981e-20 | 1.7600e-19 |
| wren | 4/4 | 0 | 0 | 0 | 0.00094575 | 0.00167619 |
| **Overall** | **24/24** | **0** | **0** | **8** | **0.00037998** | **0.00385884** |

The warnings survive successful prediction. For **heron**, the local search was incomplete. For **moraine**, multiple candidate supports remained competitive. Four case means were below 1e-18. Differences at those scales have little practical meaning given numerical integration error. No prediction score certifies the correctness of a scientific explanation.

## Earlier challenge

The first release, `38bcfb5a`, abstained on all 24 events in its own six-system challenge. Coverage was 0/24, with 24 abstentions and zero failed issued forecasts. Prediction error was undefined. The public training portion subsequently informed development of the next release. Its original omitted trials were permanently retired. The second challenge uses different systems, so subtracting the two results cannot estimate the causal effect of any particular algorithmic change. A paired comparison would require both frozen procedures to be registered on another untouched challenge.

## Audit trail

The second challenge is under the ignored local directory `output/orion-freeze-20261219/blind-2`. Only aggregate numerical results are recorded here. Keep private evaluator material separate from model construction.

| Receipt | Identifier |
|---|---|
| Release commit | `1b06050bbb945991888c9d89ad68f1e1f6e80382` |
| Protocol file SHA-256 | `7538b6bcf7690abdae1655ec0dada5baa7f1bef290e45e9b7374ecee52754dc8` |
| Sealed decisions digest | `18f7d37a08cd698ec966da7624acfe4988b46bca03658d8f5829151833f38e2b` |
| Prediction file SHA-256 | `4e7763a6cd333df1001bcc32b2f056d179eaa823270e3939b5a6e43852ba015a` |
| Verification file SHA-256 | `df47c972055e9802f0115bdc54b95749829d2141e3f77c0a06074fe1613ee6b2` |
| Score file SHA-256 | `3c257fccda6f27b6a05900bc1406c85c5998552f2394320572b679c6247ea54f` |
