# Second locked submission

Following [the new protocol](PHASE_C_ORDERED_EXCHANGE_PLAN.md), we committed
the four complete response tables for 960 fresh systems and observation-law
combinations together. There is no posterior column with an asserted
probability. Two independent local builds using six and three workers gave
the same bytes before consulting the new simulator, truths or scores.

| Commitment | SHA-256 |
|---|---|
| Public protocol, raw | `de5ab08386e5bd1e25c60e9b3d301ec2f372087829acd7d25ffb60ca6a98b477` |
| Manifest, raw | `c173d90d4b20115005e29f155c18e1f3d13891ed7e9e613856687b7002a42a93` |
| Fit panel and assignments, canonical | `9b222e2b3d83f29b9fd8969eac3ec921b6d0c00717e3e97ee40e697a826f8d00` |
| Full diagnostics, canonical | `3af5bdc7e9644eb6022fa9c587b64fe99b53be3624d31d136bec1bb5619a6027` |
| Single submission, raw | `98fd43718526db053e6d04f145b54532035e56675b12df52f0e1c352752c3669` |

The extra controls are `separate` for detecting effects without a
memory bonus, `point` for replacing coefficient distributions with
means, and `diagonal` for incorrectly treating marginal standard
deviations as an independent Gaussian noise model when that law fails.
