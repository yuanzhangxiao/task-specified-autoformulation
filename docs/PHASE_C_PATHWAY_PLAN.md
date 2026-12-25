# Study plan for assessing a pathway and a specification together

This development study changes neither the frozen constructor nor the official evaluation. Use simulated observations and public training packets only. The design was written after seeing previous T2 development analyses and before running these new statistical controls. It is an internal study plan.

## Questions

1. Can the data distinguish a delay **through a specified regulator** from a parallel response to its upstream signal?
2. Can they distinguish a response in a particular loss from a response somewhere in the stock balance?
3. How often does an assessment of all requirements agree with the truth, including when a different graph predicts the same observations?

Use one observation vector for all statements. Give a posterior conditional on the registered alternatives, a range when the prior division among identical predictions is unknown, and a separate confidence set. A statement that holds in every candidate by construction is an assumption. If a requirement is outside the analysis, keep it open. Do not substitute a product of marginal probabilities for joint evidence.

## Mathematical control

Use deviations with zero starts and known rates. External signals are $u,w$. An additional mathematical intervention $h$ enters only the regulator.

$$
\dot R=u-R+h,\quad \dot Z=R-2Z,\quad \dot V=u-2V,\qquad
\dot G=m w-0.5G-D+S.
$$

Cross an absent or present $w$ term with the following six alternatives for $(D,S)$.

| Name | Loss and other supply |
| --- | --- |
| Absent | $(0,0)$ |
| Current | $(cR,0)$ |
| Serial | $(c Z,0)$ |
| Parallel | $(c(R-V),0)$ |
| Supply | $(0,-cZ)$ |
| Mixed | $(cZ+dR,0)$ |

Include only the states each graph needs. Under $h=0$, $R-V=Z$ identically. Hiding $D$ also makes the supply and serial mechanisms indistinguishable for any $h$. Check both identities against independent numerical constructions. Distinct graphs with exactly equal parameterized predictions share a likelihood. Use equal starting mass per structural alternative and independent standard Gaussian active coefficients. This is a simulation prior, not an error model for T2.

Observe $R,G$ with or without $D$. Compare ordinary schedules with a design that also perturbs the regulator alone, keeping event count and sampling fixed. Use four events, 24 post-start measurements per channel per event at intervals of 0.25, independent Gaussian measurement errors with SD 0.15, and identical starts. Test the claims $w\to G$, a delayed $R$ route to $D$, and their conjunction. Also check a weaker delayed route to $G$. Include false claims, small effects and effects in a direction missing from the entire family.

For each design use 1,024 independent noise draws per fixed graph at unit active coefficients, add a weak serial case at 0.03, and use 8,192 independent prior predictive draws. Set the root seed to 20261225. Report support, challenge, unresolved or incompatible results, empirical errors, Brier scores for the specified prior, and sensitivity to the prior split among indistinguishable graphs. Prespecify total false exclusion budget 0.025 over all statements for one assessment, divided equally between shared lack of fit and differences between graph families. No adjustment across simulated repetitions is implied. Check nested alternatives that can approach zero effect. Do not interpret lack of rejection as confirmation.

## Public tasks

Separate the graph representation of each requirement from what the training observations identify. In particular, a measured dynamic regulator is distinct from an external forcing. Audit the frozen training-side selections against the formal tasks. Examine T2 at both observation levels and check delayed versus competing descriptions of disposal where measurable. Use the existing public interpretation, identify extra assumptions, and report conditional diagnostics separately from probability claims. Do not count two views of one experiment as independent evidence. No unregistered error scale may be used to give a calibrated T2 probability.

### Additional development comparison

After Orion found a good conditional fit using a named delayed regulator and a saturating multiplier, compare this idea against competing histories without supplying the multiplier's identity. This is a follow-up to an explored family. For every formal task with a measured regulated removal, leave one training event out at a time. On the remaining events choose the multiplier, driver, shape constants and two shared coefficients. Compare current signals only, a history of the named regulator, and histories of other signals. Search all observed dynamic signals except the removal being explained. Permit the current regulator as a multiplier for the other-history comparison. Use identity or a single nonnegative saturating multiplier, and shared signed linear coefficients. Use only post-start errors. Omitted events supply concurrent measured drivers for this conditional diagnostic. This is retrospective reconstruction, with no open-loop forecast or independent replication claim.

Code, versioned tests and a separate results note will document the realized study, departures and limits.
