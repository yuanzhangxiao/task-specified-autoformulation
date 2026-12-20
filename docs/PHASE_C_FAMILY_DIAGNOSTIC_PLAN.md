# Where internal omissions can change a fit

This is an optional selection study for the
[family comparison](PHASE_C_FAMILY_SEARCH_PROTOCOL.md). The all-event
training results for the device are already known. The omission forecasts
for the expanded families have not been scored. This note fixes the
comparison before scoring. It is a development experiment.

1. Refit each policy on every complete fitting subset. Issue every
   forecast from the supplied schedule and measured start. Score against
   post-start observations with each training subset's population output
   variance. Use equal weight per event. DOP853 is primary and the fourth
   integration mesh in training supplies a numerical check.
2. Compare the original fit, continued fitting, the broad menu and the
   same menu opened in stages. Select a **policy**, never the coefficients
   trained on a reduced subset. Compute the mean loss over events for
   each training partition. Use the smallest worst partition mean across
   the two four-group partitions as a conservative sensitivity analysis
   when the relevant future intervention distribution is unknown. Break
   exact ties by complete training loss and then fixed policy order.
   Record each partition's own choice. A policy with an unresolved
   numerical forecast cannot win this comparison. Incomplete cases stay
   in the report. Selection cannot withdraw individual forecasts.
3. The selected artifact is the corresponding model already fitted to
   **all** the training trajectories. With deterministic fitting this is
   equivalent to refitting after the decision. Keep the best complete
   training model alongside it when the policies disagree. Their different
   errors are informative. The selection statistic is not a prospective
   accuracy estimate.
4. Repeat with one event removed at a time, for attribution only. This
   separates fragility to one missing trajectory from the combined effect
   of deleting other schedules. Do not use any retrospective minimum over
   policies for an individual event as a forecast.
5. As a control for the coefficient domain, repeat the original feedback
   equations with expanded bounds on ordinary signed effects. Preserve
   rate, shape, amplitude and hidden state restrictions and the decay
   evidence. Report the effect on the original full training fit separately
   from the equal-budget comparison.

The worst-partition rule is a diagnostic for a stated loss. For two fixed
empirical event distributions, its value is the largest expected empirical
loss over all mixtures of them, because this loss is affine in the mixture
weight. This does not cover arbitrary new interventions. Both partitions
reuse the same underlying trajectories. The single-event exercise and
whole-group exercise address different availability of information.
