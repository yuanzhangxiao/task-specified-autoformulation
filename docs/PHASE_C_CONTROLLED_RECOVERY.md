# Recovery under a sustained change

This diagnostic checks a requested adaptation response on clean training trajectories. It takes the source and target roles from the supplied interpretation. It does not infer the requirement, fit a model or establish which internal state mediates the response.

## Matched evidence

Use the first monotone change of the requested source in an event. Let \(s\) be its last pre-move knot, \(h\) the first knot at the new level and \(e\) the last knot before any further change. As in the earlier sustained-event screen, require at least two constant intervals and a held duration of at least 10% of the event span. Other supplied signals must stay constant from \(s\) through \(e\). A later change cannot invalidate an earlier isolated comparison. The peak search starts at \(h\), so neither a spike confined to the ramp nor a recovery after release earns credit.

Require declared shared hidden preparation, exact agreement of **all** measured starts, fixed covariates, identical time knots and non-source histories through \(e\), and a control in which the source stays at its original level through \(e\). Keep every eligible control. A fitted replay must include the original starts. The procedure uses row positions only for indexing and ignores trajectory identifiers.

For a stepped event \(i\) and its control \(j\), use both departures on \(h\le k\le e\).

\[
 A_k = y_i(k)-y_i(s), \qquad
 C_k = A_k - [y_j(k)-y_j(s)] .
\]

For each series \(D\), find the earliest maximum of \(|D_k|\). Record its signed height \(H\) and terminal value \(T=D_e\). A return requires an unambiguous nonzero sign and \(|H|-|T|>\tau\). Opposite extrema equal within tolerance leave the direction ambiguous. Record \(|T/H|\) when defined. Small reductions and partial overshoots can pass. This is a qualitative test with no guarantee of complete or monotone recovery, accurate timing, adequate magnitude or stabilization beyond the observed interval.

Only numerical resolution enters the tolerance. Use the larger of 64 floating-point spacings at the local level and \(\sqrt{\epsilon}\) times the largest applicable excursion magnitude. Include the observed peak for fitted signals, and the two constituent departures for a difference. Check that responses before the move agree within the analogous tolerance on the common prefix. These are roundoff safeguards. No calibrated noise inference is implied.

* Observations must show a return in both views with agreeing directions and a common prefix. Otherwise the pair is unresolved.
* A model must reproduce both directions and returns on supported pairs, using its **own** extrema. Any violation on a supported pair gives a conflict.
* With no conflict, require at least one pair, full matching of eligible steps and no unresolved pair for consistency. Otherwise report unresolved. Counts of pairs and of stepped events are separate. Reused controls do not provide independent replications.

## Fitter interface

```python
from scripts.controlled_recovery import assess, contrasts, project

report = assess(brief, rows, curves, source, target)
for pair in contrasts(brief, rows, source, target):
    for mode in ("absolute", "controlled"):
        height, tail = project(pair, levels, mode)
        dheight, dtail = project(pair, tangents, mode)
```

Pass positional aliases in the public brief and full training rows in the same order as the target-name curve dictionaries. The two projection inputs are indexed by event and sample for one output, including the measured start and its zero tangent. The signed projections use **fixed observation indices** and are linear. Their peaks may differ by view. Use consistent target units and the stored observations in `pair[mode]`. Each control gets weight one divided by the number of supported controls for that step. The caller must still run the independent hard check. Malformed series, nonfinite values or changed measured starts raise an error.

## Retrospective replay

Run `python -m scripts.controlled_recovery.replay --help` for the sealed archive interface. In the existing joint study, consider all exported full-training equations with an adaptation claim in the prior public consensus, without using selector names, scores or omitted events. Require matching training seals, clean observation declarations, model scales and the earlier two-mesh check. Show the earlier absolute-only counts for context. An export without an executable vector or a failed numerical check is unresolved. This replay makes no new scientific selection. Each result is bound to the source and input digests. An interrupted run resumes by repeating the same command.
