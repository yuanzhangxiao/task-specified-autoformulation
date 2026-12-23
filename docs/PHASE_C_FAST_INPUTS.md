# Why did the hard device miss the two fast inputs?

23 December 2026 · Analysis after the [official test](PHASE_C_FORMAL_TEST.md) · [Reproduce](../scripts/paper_evidence/README.md)

**The fitted model learned a response that repeats too soon on the fast
sine wave. On the accelerating wave it treats a sharp fall like a rise
in an earlier training run.** Both failures concern how the hidden states
represent the history of the input. We can show a limitation of these
particular states and a class of output equations. The observations leave
open which alternative mechanism would work.

Both public presentations gave identical trajectories. Counting the two
events twice, as registered, gives four of 168 forecasts and 71.7% of
the sum of event NMSEs. All remain in the primary score. No model, solver
choice or coefficient changed during this investigation. All comparisons
below are descriptive and were chosen after seeing the test results.

## What changed in the input?

The hard task supplies the external command and the output at time zero.
Each event starts from the same hidden preparation. The easy task also
supplies two sensor histories throughout. The tasks use different fitted
equations. Both use the same output histories and the same normalization.

| Command | Split | Amplitude | Period | Hard NMSE | Easy NMSE |
|---|---|---:|---:|---:|---:|
| Fastest sustained training sine | Training | 0.8 | 8 | 0.03004 | 0.14498 |
| Accelerating sine | Training | 0.8 | 32 to 8 | 0.02904 | 0.04388 |
| Faster validation sine | Validation | 0.7 | 12 | 0.04052 | 0.02077 |
| Fast sine | Test | 0.8 | 5 | 2.26429 | 0.07088 |
| Accelerating sine | Test | 0.9 | 20 to 5 | 2.17861 | 0.03019 |
| Larger pulse | Test | 1.2 | Single pulse | 0.01677 | 0.02050 |

The fastest sustained training frequency was 0.125 cycles per unit time.
The test sine ran at 0.2, with 50 sampling intervals per period. The second
test command swept through frequencies `0.05 + 0.0025 t`. It crossed 0.125
at time 30. Even sharp training pulses do not reproduce repeated reversals
at that rate. The fast sine retained the training amplitude. The sweep also
changed its amplitude and preceding history. Two examples cannot identify
frequency as the sole cause or establish a sharp failure threshold.

### What the frozen equations did

The hard model has three internal variables. The first filters the input,
the second responds to activation and feedback, and the third follows and
feeds back on the second. These are roles in the fitted model. In those
coordinates the physical output obeys, to the shown precision,

$$
\dot y=-0.114225y+r(h),\quad
r(h)=-0.29202+1.38677\tanh(0.18711-2.19387m+0.25000x+1.86896v),
\quad h=(m,x,v).
$$

Here $r$ is the net contribution from the internal variables, including
the constant. Over a time span $P$ the endpoints alone give the
exponentially weighted mean contribution required at decay $\lambda$,

$$
a=e^{-\lambda P},\qquad
\bar r=\frac{y(t+P)-a\,y(t)}{(1-a)/\lambda}.
$$

This follows by integrating the scalar equation. It requires no derivative
estimates or unobserved simulator states. For the observed series it is
a diagnostic at the stated decay. It does not assume that the simulator
really has the fitted hidden variables.

| Event and window | Observed output | Forecast output | Required mean contribution | Fitted mean contribution |
|---|---:|---:|---:|---:|
| Fast sine, 20–25 | −6.627 → −0.082 | −8.752 → −9.484 | +0.961 | −1.192 |
| Fast sine, 45–50 | −8.530 → −1.510 | −10.390 → −10.433 | +0.868 | −1.198 |
| Accelerating wave, 40–55 | +0.374 → −9.231 | +0.342 → +3.873 | −1.296 | +0.531 |
| Accelerating wave, 45–50 | −4.349 → −7.773 | +1.590 → +3.204 | −1.395 | +0.605 |

**Fast sine.** The fastest training sine kept both outputs low late in
the event. At period 5 the device instead recovered twice. The model
continued to pull the output down. Across the last 20 units the observed
standard deviation was 3.93, compared with 0.117 in the forecast. One of
the two easy-task sensor values at times 50, 55 and 60 changed from 0.398
to −1.598 to −0.982. Those are the same phase of the command. The hard
model's hidden variables nearly repeated at that phase. The supplied
sensor shows that the device had continued to change.

**Accelerating wave.** The forecast was close at time 40 and then rose
while the true output fell. The final third accounted for 96.97% of
the squared error. At time 60 the output error
was +9.676. Propagating only the error present at time 40 through the
fitted decay contributes −0.003. The contributions from then on account
for +9.679. This decomposition conditions on the fitted hidden trajectory.
An earlier error in a hidden state could have persisted even when the
observable output matched.

In the interval from 50 to 55 the third internal variable contributed
−1.015 on the fast sine and +0.470 on the accelerating wave to the
argument of the hyperbolic tangent, averaged over left endpoints. Each
exceeded the other two variable contributions in absolute value. This
explains how the fitted equations gave opposite responses. It gives no
physical identification of the third state.

## What changing the output equation alone could accomplish

Fix the fitted hidden paths, measured in their deployed coordinates.
They evolve independently of the output. Consider any replacement
$\dot y=-\lambda y+g(h)$, where $g$ is time independent and has Euclidean
Lipschitz constant at most $K$. The frozen function has
$K=|1.38677|\lVert(-2.19387,0.25,1.86896)\rVert_2\simeq4.012$.
We use the unrounded coefficients throughout. A different scale for the
states changes this sensitivity restriction.

### Two consecutive sine cycles

Compare times 50–55 and 55–60. A second implementation checked the
three internal coordinates at all 3,200 corresponding Runge–Kutta stage
pairs. Their maximum Euclidean distance was $D=0.00011221$. The measured
endpoints were −1.51035, +0.50900 and −4.54854.

Over each cycle the output advances as $\hat y_{i+1}=a\hat y_i+B_i$.
With nonnegative decay and the same grid, $0\le a\le1$ and
$|B_1-B_0|\le PKD$ whenever the source weights are nonnegative and sum to
at most $P$. This holds for the classical fourth-order Runge–Kutta update
with $0\le\lambda\,\Delta t_\text{substep}\le1$. The hidden trajectories
remain unchanged when this scalar decay is varied. Define
$d_1=y_1-y_0$ and $d_2=y_2-y_1$. For errors bounded by $E$ at the three
endpoints, the triangle inequality gives

$$
E\ \ge\ \min_{0\le a\le1}
\frac{[\,|d_2-a d_1|-PKD\,]_+}{2(1+a)}.
$$

The two changes were +2.01935 and −5.05754. They require offsets
differing by at least 5.05754 for an exact match. The model with
$K$ as above allows only 0.00226 or less. The lower bound on the largest
of the three errors is **1.76866** even allowing a different decay.
An exact fit would require a sensitivity of at least 9,014 in these
coordinates. This is a necessary condition, with no claim of sufficiency.

### Similar states during the two accelerating waves

Divide each recorded event into 12 successive five-unit windows. For
each, choose the closest segment of a training event by root mean squared
Euclidean distance of the hidden states at 51 knots. Use all possible
starts on the training grid, omit the query event itself, and ignore both
measured and predicted outputs in the matching calculation. Training
comparisons still use states of a model fitted on all training data.

For the test window 45–50 the closest match is 53.2–58.2 in the training
sweep. Training output rose from −1.369 to +1.083. Test output fell from
−4.349 to −7.773. The model gave nearly the same mean contribution in
both windows, +0.573 and +0.605. The observations require +0.487 and
−1.395. The gap between these required contributions is **1.883**.

At the frozen decay, write $a$ for the numerical retention and $w_j$ for
the nonnegative weights multiplying the source at each solver stage in
a window. Set $W=\sum_j w_j$. A common $K$-Lipschitz function permits
a difference in mean contributions of at most

$$
D_g=K\sum_jw_j\lVert h_j-\tilde h_j\rVert_2/W.
$$

Here $D_g=0.510$. As each mean depends on two endpoints, one of the
four output errors must have magnitude at least
$W[1.883-D_g]_+/(2(1+a))$ using the unrounded values, about **1.67**.
The lower bounds on windows starting at 40, 45 and 50 were 0.73, 1.67
and 0.75. The largest over the 192 training comparisons was 0.48.
The accompanying CSV records all 312 windows, including zero bounds.
The bounds concern the numerical grid. These floating-point checks are
descriptive and supply no sampling confidence intervals.

### Other explanations

* **Decay.** Two zero-command training runs start at +0.5 and −0.5.
  Under a common internal trajectory their difference should be
  $\exp(-\lambda t)$. The endpoint ratio gives 0.11422478, consistent
  with the fitted rate. The largest error in the difference across the
  grid is below $1.4\times10^{-8}$.
* **Numerical integration.** The alternate integrator differed from the
  frozen output by less than $6\times10^{-11}$ training standard deviations
  on both events. The stage replay matched all 26 saved hard trajectories
  within $2\times10^{-13}$ output units. These checks concern the supplied
  interpolated input. They cannot exclude a mismatch with a continuously
  generated input between samples.
* **Saturation.** The output source is limited to [−1.679, +1.095].
  Thirteen of 16 training events need larger positive values somewhere.
  Keep the decay and these bounds but allow an arbitrary source in that
  interval. The smallest possible maximum errors are 0.156 and 0.384,
  versus actual maxima of 11.30 and 13.16. The range restriction alone
  forces much smaller errors. This calculation gives the relaxed source
  access to observed values and serves only as a bound.

For the last calculation, starting at the exact initial value, propagate
the permitted interval to the next time and intersect it with the
measured value plus or minus $E$. With nonnegative retention the propagated
interval is exact for an arbitrary bounded source. Its lower endpoint is
the maximum of propagated earlier lower limits and its upper endpoint is
the minimum of propagated upper limits. Checking each earlier lower limit
against the new upper limit, and conversely, at each time is sufficient by
induction. Solving these pairwise inequalities gives the exact minimum
for this relaxation. Unit tests compare it with a separate linear program.

## What would discriminate among explanations?

For a new experiment, vary the period, amplitude and preceding history
independently. Give pairs the same final command after different earlier
oscillations. Compare three choices at matched fitting effort on fresh
events. Change only the output function, refit the existing hidden
dynamics, or allow an additional time scale. Separately vary how many
fast training cycles are available. This can distinguish a weakly informed
fit from a restriction imposed by the dynamics. None of the present
bounds proves that a fourth hidden state is necessary. Keep these two
published test cases out of every revision and selection decision.
