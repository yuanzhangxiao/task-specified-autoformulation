# Locked submission before unblinding

The [registered decision procedure](PHASE_C_ORDERED_ASSESSMENT_PLAN.md)
produced all 144 responses under the external protocol. All digests below
were obtained before consulting any scoring code, strata, truths or scores.
One worker from a clean directory and a four-worker run agreed byte for byte.
A checkpoint resume produced exactly the same files.

| Commitment | SHA-256 |
|---|---|
| Public protocol, raw | `d626e2279c32f052270679391af4ff8ae274a9ba959d3bda90e2c2b8c0f5669a` |
| Public manifest, raw | `566b56a8237d7f15e5f0c9804e1fdf729cb6f006cf0d954be53a9b46d7c36db0` |
| Predictions from A, canonical | `8742ba0df91253098bdc088c8b1d96772c6ae2e05dcf96ea6b6b55ddcd3c40ce` |
| Full diagnostics, canonical | `6ba66ae021add22c2e49a4afbe4a22dae7a92c01f79570a94b7cc7330db9e4a7` |
| Single external submission, raw | `baf0c793416f3937408b517273c83ed57f309b66ac7bbf2fce8111fd2174de13` |

Both panels are physically present in each public file. Issuance computes
its summaries from the common design and panel A outcomes only. The second
command requires the complete first commitment and verifies predictions
before computing ranks and model probabilities. This is procedural
separation. The generating equations and answer key are withheld from the
evaluator by a different agent sharing the same machine. No official
evaluation split enters this study.
