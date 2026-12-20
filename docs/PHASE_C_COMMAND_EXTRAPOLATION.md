# What happens when a complete input schedule is new?

20 December 2026 · Development challenge, fixed before issuing these forecasts

The first [shared graph comparison](PHASE_C_SHARED_GRAPH_CHOICE.md) omitted
groups of events by identifier. Some events in different groups use the same
command and different initial outputs. The stress test asks how the same
automatic constructor behaves when it must extrapolate to a different set of
driving schedules.

## Freeze

Use the eight public training packets on which the new procedure changed
at least one graph choice in the first comparison. Count both descriptions
where an experiment has been repeated under another name. This roster was
chosen from previous results. It cannot supply a fresh estimate for the
whole suite.

Do not change the interpreter, graph families, optimization, selection,
thresholds or fallback. Call the public constructor separately on each new
fitting complement, with no prior graph supplied. Store its four comparator
policies along with the primary choice. Freeze all 32 decisions before any
omitted forecast is made. Freeze all curves before scoring. Use the earlier
post-start NMSE relative to fitting standard deviations, mean over targets,
then equal event weights. Compare each procedure to the old one fitted
**on these same complements**. Include all errors, warnings and substitutions.
Report counts of prominent peaks, their ordered and dominant times with
the existing tolerances on informative events. Individual missed peaks are
distinct from small average NMSE. Do not select a new policy using these
outcomes.

## Partition problem

Only the evaluation harness sees the list of external schedules for the
split. It receives their identifiers, times and input values. It cannot
read targets, initial outputs, auxiliary histories or later fit errors.
For grouping, express time as a fraction of each event's duration. For
each input, center by the common minimum and divide by its range over the
design. Treat constants as zero. Interpolate at the **union** of normalized
time knots. Merge any identical designs after rounding normalized values
to 12 decimals. This deliberately groups even time-rescaled copies. The
model still sees the original knots, amplitudes and duration.

Let \(w_i\) be the number of events in design \(i\). Compute squared
distance \(d_{ij}=\int_0^1\|u_i(t)-u_j(t)\|^2\,dt\). On an interval of width
\(h\) with endpoint differences \(a,b\), linear interpolation contributes
\(h(a^2+ab+b^2)/3\) for that channel. Partition the distinct schedules
into four nonempty groups (or fewer if there are fewer designs). In
lexicographic order minimize

\[
\Bigg(\sum_G W_G^2,\quad
\sum_G\frac{1}{W_G}\sum_{\{i,j\}\subset G}w_iw_jd_{ij}\Bigg),
\qquad W_G=\sum_{i\in G}w_i.
\]

The first term balances the number of events subject to keeping duplicate
commands together. The second is the total squared distance of inputs from
their own group's average curve. Grouping similar inputs places nearby
examples on the same side of the split. This does not guarantee all points
in an omitted group are outside the fitting range.

## Algorithm and guarantee

For at most 16 distinct designs, use an exact subset dynamic program up to
roundoff. At remaining set \(S\) and group count \(k\), enumerate each
nonempty subset containing the first remaining design. Add its cost to the
best result on the complement with \(k-1\) groups. Memoize. Every partition
has exactly one group containing that first design. Both objectives are
additive, so induction gives the lexicographic optimum. To save work the
implementation bounds the first objective by a feasible greedy assignment.
It prunes only when even splitting the remaining **events** independently
as evenly as possible cannot meet the remaining budget. That relaxation
is a lower bound because it drops the indivisibility of designs.

For \(d\) designs, a bound on the first cost of \(B\), and \(k\) groups,
a conservative implementation bound is \(O(kB\,3^d d^2)\) time and
\(O(kB\,2^d d)\) memory, apart from the input preprocessing. The budget
factor accounts for caching with distinct residual bounds. Larger panels
use a greedy assignment followed by improving pair swaps, which carries
no exact optimality claim. No test outcomes or selection labels enter the
partition. The optimality claim concerns grouping alone.

## Supplement fixed during fitting

The input design can place all completely flat inputs on the same side.
One fitting complement then lacks a whole event at constant input. In its
training rows, six other events still have at least three prominent
alternating extrema occurring **within** intervals of constant drive.

The first study stays unchanged. In a separate comparison extend the
oscillation detector on every fitting subset. Permit the same evidence from
a maximal interval of at least five samples with exactly constant command.
This is the minimum number of samples for three strictly internal extrema.
Split wherever adjacent values differ. Linear interpolation guarantees a
constant input throughout each retained piece. Use the original fitting
normalization and prominence of 0.25 pooled SD. Count only internal extrema.
A changed command can cause transient ringing. The test only nominates a
feedback hypothesis.

Run this supplement only where the previous detector found no whole event.
Require the original public permission checks and signed-output scope. Fit
the two families on the **entire** complementary training trajectories,
including input changes, without reinitializing a hidden state at a segment
boundary. Apply the same training comparison to choose an eligible family.
Fall back to the previous numerical forecast if necessary. Seal decisions
and curves before joining the original scores. Check every new forecast
against an independent adaptive integration with an error threshold of
0.001 fitting SD. Preserve the primary command-group results.

## Reproduce

Use a separate directory for each stage. Pass the eight training packet
directories as positional arguments. To resume, repeat the same commands.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m scripts.graph_extrapolation.train --root "$B/schedule-extrapolation" \
  --workers 6 "$@"
python -m scripts.graph_extrapolation.compare --root "$B/schedule-extrapolation" \
  --out "$B/schedule-scored" --workers 4 "$@"
python -m scripts.graph_extrapolation.plateau --root "$B/plateau-supplement" \
  --workers 2 "$@"
python -m scripts.graph_extrapolation.extension --root "$B/schedule-extrapolation" \
  --source "$B/plateau-supplement" --original "$B/schedule-scored" \
  --out "$B/plateau-review" "$@"
```

## Results on whole groups of commands

All 32 fitting complements completed. All 128 requested trajectories got
a prediction, without a simulation failure or a sampled domain warning.
Use post-initial NMSE averaged equally by target and then by event.
The first column evaluates the earlier forecast-all procedure on these
same complements. The second uses the new public graph panel and its
training choice. The third also allows oscillation evidence inside a
constant interval. The last includes [six extra
fits](PHASE_C_ORION_GROUPED.md) to rank two feedback hypotheses.

| Training packet | Earlier | Revised | Allow constant intervals | Also compare omitted commands |
|---|---:|---:|---:|---:|
| Anonymous CSTR easy | .029696 | .000030 | .000030 | .000030 |
| Anonymous CSTR hard | .087992 | .000019 | .000019 | .000019 |
| Hard device | .994908 | .767495 | .501770 | .641401 |
| Anonymous hard device | .994908 | .767495 | .501770 | .641401 |
| T2 hard | .115566 | .010057 | .010057 | .010057 |
| Anonymous T2 hard | .127642 | .010057 | .010057 | .010057 |
| Perturbed T2 hard | .259340 | .028293 | .028293 | .028293 |
| Anonymous perturbed T2 hard | .193145 | .028293 | .028293 | .028293 |

The third column improved 60/64 predictions on the first four packets and
64/64 on the other four relative to the earlier pipeline. Its mean across
all 128 is .135036, versus .350400 earlier. The median falls from .080151
to .004426. The worst error still rises from 2.75684 to 2.85624. Paired
wordings are useful controls and should not be treated as independent
trials. Both older and newer constructors were developed using this suite.

**What the interval check changed.** For one input group there was no
constant command spanning an entire fitting event. The whole-event trigger
therefore sent the earlier revision down a different path. The interval
version found sufficient evidence in six fitting events. It changed only
four predictions, repeated in both descriptions. All four improved.

| Omitted event | Revised, whole events only | Allow constant intervals |
|---|---:|---:|
| 000 | 1.29507 | .04863 |
| 003 | .57262 | .06005 |
| 014 | 1.29803 | .05152 |
| 015 | 1.29229 | .04622 |

A single changed group is modest evidence. In particular, repeating the
wording does not supply a second numerical test. An interval can contain a
transient damped oscillation. This is evidence to try a model and check its
predictions. The data do not establish a persistent internal oscillator.

**Peak timing.** On canonical T2 hard the earlier model passed glucose
and insulin timing checks on 7/11 and 0/11 informative meals. The revised
choice passed 11/11 and 9/11. Mean absolute dominant-peak errors fell from
14.00 to 1.18 and from 32.27 to 1.82 minutes. It recovered both insulin
peaks on 3/4 two-peak events. In event 004 it added an early peak at minute
42. In event 015 it predicted the later peak at 100 instead of 101 minutes,
but omitted the first one. No administered insulin varied in that fitting
set. In both perturbed presentations the revised graph passed 11/11 glucose
checks and 7/11 insulin checks. A small first insulin peak remained difficult.

Independent DOP853 replay covered 194 primary graph-event combinations
and 16 additional ones. Maximum discrepancies were below 6.48e-6 and
1.65e-8 fitting SD respectively. The score digests were unchanged after
resuming the training, prediction, verification and scoring commands.

| Receipt | SHA-256 |
|---|---|
| All 32 training decisions | `2c4faa7cebc48d24f9f8a4eb3f9280441c0fcae94fa880f35178ead2624a54df` |
| 128 primary predictions | `1a76533b5929dff6ffa5693143f9109fac0505d9810f2f17f6afc4bce601a456` |
| Primary scores | `c471b9331753d73d999e3949f971eb03f8f0edad739ed5dc8c9187bae1f1107a` |
| Interval comparison | `6e68655cc76670c5cc507fa3e78de607f301e4df6a33c2c86c35cbc4ba15b451` |
