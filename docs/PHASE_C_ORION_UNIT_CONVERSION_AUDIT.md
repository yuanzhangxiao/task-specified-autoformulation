# Does a change of units create false evidence of independent variation?

19 December 2026 · [Reporting protocol](PHASE_C_GRAPH_PRECISION_PROTOCOL.md) · [Research interface](../scripts/graph_release/research.py) · [Precision check](../scripts/graph_release/precision.py)

**The reporting guard closed the observed gap on this synthetic control.** An exact affine link between two drivers survived some unit conversions only up to rounding. The previous report supplied a probability for three of the five encodings of the linked design. The new report withheld it in all five. The forecast and the underlying scientific assessment were preserved in every run.

## Independent results

The evaluator registered the inputs and expected behavior before testing the added reporting layer. The 20 packets reuse the same 24 synthetic training events. They are a controlled comparison of representations, not 20 independent statistical trials. No official data or earlier blinded panels were used.

| Training design | Probability withheld previously | Withheld now | Relative distance of dial to an affine relation |
|---|---:|---:|---:|
| Linked before changing units | 2/5 | 5/5 | 0 to 4.99e-17 |
| One floating-point step of additional variation | 0/5 | 5/5 | 3.81e-17 to 6.67e-17 |
| Small resolved contrast | 0/5 | 0/5 | 3.98e-8 to 1.10e-6 |
| Independent variation | 0/5 | 0/5 | 0.00791 to 0.20949 |

Both the named prohibition and the joint statement had the same disposition. Two exact cases retained their original classification. Eight newly withheld cases reported `rounding_sensitive_design`. All ten withheld results showed a null probability, bounds [0, 1] and no model-specific risk estimate. The 0.5 midpoint is a conservative reporting decision. It gives no evidence of equal scientific odds. The other ten retained their underlying conditional scores.

The evaluator checked all 40 squared distances against an independent exact calculation. For centered sums of squares $S_{xx}$, $S_{yy}$ and centered cross product $S_{xy}$, the squared distance of $y$ to the affine span of $x$ relative to the recorded magnitude is

$$
d_y^2 = \frac{S_{xx} S_{yy}-S_{xy}^2}{S_{xx}\sum_i y_i^2}.
$$

Both columns varied in these controls. Swapping them gives the other distance. Using rational representations of the stored floats, all 40 fractions matched exactly. The registered cutoff is $d \le 2^{-48}$. The two groups are well separated from it, so this check does not calibrate the cutoff.

The earlier and updated runs produced byte-identical fitted exports and underlying disclosure files across all 20 packets. All 480 training trajectory replays, totaling 6,240 scalar values, agreed exactly. These replays check reproducibility only. The new report also names the interpolation convention. A separate input-only check flagged a start and a signal beyond their training ranges. An in-range change breaking a rounded relation triggered no warning because prediction checks selected exact equalities and ranges.

## Limits on interpretation

The check measures relative perturbation in Euclidean norm within a single signal role. It gives no bound on each individual reading and makes no assumption about instrument resolution. A small but resolved change can still be too weak for practical identification. The raw norm in the denominator also depends on the origin of the measurement scale.

In the independent-variation control, multiplying the dial reading by 1.8 and adding 32 changed the reported conditional probability of the prohibition from 0.86144 to 0.63092. The three pure rescalings preserved 0.86144 to the displayed precision. Both before and after the offset, independent variation was present and the reporting guard passed the underlying score through unchanged. Thus a retained score remains conditional on the fitted candidate set and its representation. The check does not make the model search or every scientific probability invariant to changes of units.

## Reproduction

Use the public prompt `Predict mass. Use measured initial values. dial cannot affect mass. Gaussian SD for mass = 0.0125.` and the default Gaussian procedure. Generate 24 events in order, numbered `train_000` through `train_023`. For zero-based event $i$, set $j=\lfloor i/2\rfloor$. Sample at $t_k=k/8$ for $k=0,\ldots,12$.

- Set load $u_k=(5+\lfloor j/3\rfloor)/8$ when $1+(j\bmod 3)\le k<6+(j\bmod 4)$. Else use $(j\bmod 3)/16$.
- Start mass at $1.25+(j\bmod 3)/8$. Accumulate increments $0.375(u_k+u_{k+1})/16$ before adding noise. Use one NumPy `default_rng(3298401)` and draw `normal(0, 0.0125, 12)` once per event for noninitial readings. Reuse these targets for every packet.
- Start with dial $v_k=3u_k/4+5/16$. The linked control keeps it. In the other designs change only odd-numbered events. At $p=2+(j\bmod 8)$ use the next binary64 value toward positive infinity or add $2^{-18}$ for the two small contrasts. In the independent control add 0.375 within one sample of $p$ and subtract 0.125 elsewhere.
- Encode the two inputs as $(c u, a v+b)$ with $(a,b,c)$ equal to $(1,0,1)$, $(1/16,0,8)$, $(0.01,0,1)$, $(1.8,32,1)$ and $(0.001,0,1/60)$. Keep auxiliary and covariate maps empty.

Run `python -m scripts.graph_release.research fit --public PACKET --root NEW` per packet in a fresh directory. Compare the sealed `science/summary.json` statements with `report.json` under `scientific_review.statements`, especially `mass/forbidden_dial` and `joint`. The independent check also retained separate runs of the earlier interface.

| Audit item | Identifier |
|---|---|
| Prospective packet protocol SHA-256 | `3575fc0ad691fc36fd3b245746a8598205e63b546b51eebf54b5ea3896700b35` |
| Earlier and updated entry points | `ad742a97` and `b85c10ef` |
| Updated reporting identity | `f8e1cee0c3354b3a0587e3f83f9665fda59bffd824842e2847dda589773ca6bb` |
| Unchanged estimator identity | `46720e359ec08c4d859cbf3c4ee45fd38660c09ae124e24494b9f5a732d1cad5` |
| Independent results SHA-256 | `ed3b41ef0434fdca5e4a600aab9c153503f6e7bc5f1ea7e2f201055b3827c14b` |
