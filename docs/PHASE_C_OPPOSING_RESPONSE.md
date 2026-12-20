# Can a learned opposing response replace a fixed linear follower?

This development experiment changes the internal equations of a signed
feedback loop. It keeps four states. It was motivated by the earlier
[response-window study](PHASE_C_RESPONSE_WINDOWS.md). That study had
already shown errors on omitted commands. This is an exploratory comparison.

## Graph edit

For any fitted [cycle](PHASE_C_ORION_CYCLES.md) with the required preparation,
try a pair of saturating responses. Use its orientation and scales.
Let \(f=\tanh(su)/s,\ q=f-m,\ R=1+\eta(sm)^2\).

\[
\begin{aligned}
m' &= k q,\\
x' &= a R[\tanh(\beta x-wv+b+g m+j q)-x],\\
v' &= \nu R[\tanh(\alpha x+h+r m+\ell q)-v],\\
y' &= B + A\tanh(c x+d+e m+p v)-\lambda y.
\end{aligned}
\]

The memory \(m\) starts at zero. Both internal levels \(x,v\) have shared
initials in \([-1,1]\). The output starts at its measurement. Positive rates,
\(\eta\ge -0.5\), \(\alpha,w>0\) and \(\beta>1\) constrain the feedback
signs. Since \(|sf|\le 1\), \(|sm|\le 1\) and \(R\ge 1/2\). Both response
equations point inward on the boundaries of their unit intervals. The
bounded source and positive output decay then bound the measured coordinate.
These bounds do not imply sustained oscillations for every gain.

* **Stored drive** sets \(j=\ell=0\) and fits 21 constants, with the output
  decay fixed from matched starts when supported.
* **Stored drive plus innovation** also fits the responses to \(q\), giving
  23 constants. No arbitrary layers or functions of future outputs are used.

Estimate the rates and signs using only the fitting subset. Rescale both old
internal coordinates by 0.75. At candidate response rates, invert the clipped
saturation on the previous vector field and use bounded linear least squares
to initialize the gains. Choose a rate by forward derivative error. Continue
the internal field from the old equations to the new equations at mixing
weights 0.25, 0.5, 0.75, 0.92 and 1. The last stage and subsequent refinement
use the independent new graph alone. Each alternative gets up to 640 residual
evaluations. This is a search for improvements from a given starting model,
without a guarantee of globally optimal coefficients.

Require a lower training loss and keep previously correct intervention
directions. Rank the remaining options, including the predecessor, by the
same training loss plus command sensitivity and plateau-range criterion.
Verify simulations, pathways and the signed preparation. Retain the
predecessor in a failed numerical arm. Lock the decisions before prediction
and the predictions before scoring.

## Results on complete omitted commands

The two public descriptions gave the same scores on the same 16 events.

| Choice | Mean NMSE | Median | Worst | Better / worse than predecessor |
|---|---:|---:|---:|---:|
| Lagged inhibitor | 0.39611 | 0.12575 | 2.55109 | 0 / 0 |
| Stored drive | 0.91941 | 0.65873 | 4.49186 | 5 / 11 |
| Stored drive plus innovation, with fallback | 0.51569 | 0.23394 | 2.55109 | 3 / 5 |
| Training choice | 0.39611 | 0.12575 | 2.55109 | 0 / 0 |

The innovation arm reverted to its predecessor on two of four subsets and
on the all-event fit. The largest fitting-grid discrepancy was 0.299 output
standard deviations. A separate audit of **every** endpoint, including all
six rejected fits across both wordings, found no reduction in fitting loss.
Successive fine grids and an adaptive DOP853 replay agreed within 0.0000025
standardized units on the four coordinates. Thus resolving the numerical
issue alone could not justify accepting these particular coefficients.
Keep the edit outside the main pipeline.

## Reproduction

Run on the same signed public packets used in the cycle study. The two
commands require its sealed initial fits. They check those fits against the
correct public training subset, with no official validation or test rows.

```bash
python -m scripts.opposing_response.study --workers 2 \
  --source "$CYCLE_PANEL" --root "$ALTERNATIVES" "$PUBLIC_A" "$PUBLIC_B"
python -m scripts.check_opposition --source "$ALTERNATIVES" \
  --root "$ALTERNATIVE_AUDIT" "$PUBLIC_A" "$PUBLIC_B"
```

Score digest `960c922e6cf7ef6e2405614a8882ecaf372484a2706b6ca7aef7548d01e73c06`.
Endpoint audit `e49a5f1c5e2e15d64d39d43182700ba33640637b538373226bc6a9b769ca13e2`.
