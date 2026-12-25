# Allocation study · forecast commitment

These are SHA-256 commitments to the complete prospective predictions before
scoring any of the three panels. The study uses the [registered draws](PHASE_C_FIT_ALLOCATION_PLAN.md),
the [additional measured records](PHASE_C_FIT_ALLOCATION_TRANSFER.md),
the [allocation rules](PHASE_C_FIT_ALLOCATION_METHOD.md) and
the original Qwen and numerical searches. The method was frozen at
`b956f2477ad17420b63be176905209b11ce8f56a`. The [replay instructions](PHASE_C_FIT_ALLOCATION_REPLAY.md)
cover the main and supplementary arms.

| Prospective records | Qwen state and function jobs, seed 617 | Seed 829 |
|---|---|---|
| Simulations, first two draws (set-a) | 2612646, 2612647 | 2612648, 2612649 |
| Simulations, final two draws (set-b) | 2612650, 2612651 | 2612652, 2612653 |
| Measured devices (equipment) | 2612687 | Same allocation |

## External checks for the scoring commands

| Before opening response arrays | Commitment |
|---|---|
| Original, fixed, adaptive and single-switch forecasts | `0a9109dddd6c8960a3193ccd82ed4bfe59c35f2a06ed35b18f4ed74c341b178a` |
| [Every alternative schedule](PHASE_C_FIT_ALLOCATION_ROUTING.md) | `a065ed82a9703a98e25a9a41c9980c2b8a5638500128e73653a490f1e9127003` |
| [Three final-round searches from a shared parent](PHASE_C_FIT_ALLOCATION_PARENT.md) | `4bb6f59a215aa4a81dc1c31be961b4156cb237cd2e78cf00979b2510bfeeda84` |

Each panel commitment binds the verified proposal journals, original
searches, allocation histories, command-only predictions, cold runs
and supplemental stopping rules. The following references allow a
partial replay to be checked before assembling all panels.

## `set-a`

| Record | SHA-256 |
|---|---|
| Design | `0a923ff42721a495e05abc50b8d19a72d5aacdca80a1181510f8782eb3c059a4` |
| Latent state audit | `9520ca06f59403529f845310d8833627a72c2eec1e1645e35430f5871559ba71` |
| Function audit | `886e6d9904821d9050918c78a41f5446dcee5f3fa1f004313394e20f3ed6b576` |
| Verified chain | `3f938a28bb1c1a71fcfd41eeb7a9fa10403ca64d006b7775ea1196ab71ca9753` |
| Search record | `505ba041de86642192526c5dd715c10352e2c7fc785ec313e57f1da7c3673086` |
| Issued forecasts | `595eff68a38ffbf323194dbfa8ea013bd50f5d9912c401b32ef126f10e98ac93` |
| Panel commitment | `8f986175f8fdb319f8687d6fef7683a55eb2fcc817185a2065b266b3245f9d24` |

## `set-b`

| Record | SHA-256 |
|---|---|
| Design | `4c17196230b02fb2a73d20f9ebf04c7eb702daec06b2fa079e4d808c5ffe9879` |
| Latent state audit | `4c8fefd60ebc6b95c680ef021c431e37b0bb92e3df7e9df8a48385f0789e80ff` |
| Function audit | `779e74470b86b51292f4e4ae02a0e38afd507d52a0b67e03eae98b07c8414743` |
| Verified chain | `f4981e7e3e9ecd493174ca50a32d593731c45a96809b1feeb6754e6f49fced9d` |
| Search record | `d626489b35d8ac7c6c0bdfd2369cd3700637c9e80138ab8fbc1d4c2cee02bb86` |
| Issued forecasts | `f165cf7ef85eff38cf5d446e81d4d686c8220e7911e71e7e9e1a0fca83ddf100` |
| Panel commitment | `b8273cc9b2f8fedb2e7edc5b8895319a71c9b4c65b57eaf5fc9c3d81ba1bf010` |

## `equipment`

| Record | SHA-256 |
|---|---|
| Design | `5a0d926e77591138a1e6bdfd7ac0280f33bbf6dc8a9c690232dcb1a1ba025f5d` |
| Latent state audit | `dc9a93ab4677423dc152a41647190d33b880426b3a92b6195d5f8e022cc735c3` |
| Function audit | `23eb32b3871ec191f550804e58a671b3d89099d8b3046bcf7d7d40474c46cb29` |
| Verified chain | `d14b3c36facc33220c82f30e26e9a456d10be17c83e94dde5e551fff151fd4e1` |
| Search record | `3fcac5c5cb6fc14b0196f210194a665a90fd665e202f5a683005976d354e0565` |
| Issued forecasts | `f64715b43e7c482af32c8e4036ac4a294dbfb0dbc57369a2a845b349f1273d76` |
| Panel commitment | `76766a7d4194abe0a926cb994014da6fb841df6df994995ed24f5ab163a89880` |

## Example chosen from the training decisions

Use the laboratory dryer to illustrate a switch, regardless of its
forecast scores. It was the only measured device for which the LF
decision at fit 12 switched back to numerical fitting for the remainder.
The two seeds receive the same training observations.

| Seed | Fits paid | Best numerical NMSE so far | Best guided NMSE so far | Next fits |
|---|---:|---:|---:|---|
| 617 | 6 | 0.0736869 | 0.0622846 | Four numerical, two guided |
| 617 | 12 | 0.0375709 | 0.0447429 | Twelve numerical |
| 829 | 6 | 0.0736869 | 0.0736869 | Twelve guided |
| 829 | 18 | 0.0736869 | 0.0259888 | Six guided |

These are internal scores on a reserved part of training. The first
four fits are common. Counting them on the numerical side gives 20/4
and 4/20. Only two and eight of these 24 fits, respectively, received
priority from an explicit Qwen nomination. The remainder in both
cases were ordinary numerical offers. This example describes how
a branch is selected. Its performance on the continuation is unknown
at the time of this commitment.

## Two simulated contrasts chosen using only training data

Also retain the simulated output and seed with the largest increase
and the largest decrease in internal utility for adaptive LF relative
to fixed 18/6 LF. This spans the observed range of this criterion.
It is deliberately selective. The primary estimates always use all
192 systems and both seeds.

| Anonymous key in set-b | Seed | Minimum reserve NMSE with 18/6 | Minimum with adaptive LF |
|---|---:|---:|---:|
| `3a0ed4bfbab67375602f3dab` | 829 | 0.14826780 | 0.03812788 |
| `0f36cd6947d212a740399e0f` | 617 | 0.19029479 | 0.23109877 |

These extrema use the best *available* score before simplicity selection
and gain refitting. They need not bracket the errors on new interventions.
