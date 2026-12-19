# Training-only recovery for withheld forecasts and scalar warnings

This is an opt-in development comparison on the [protected rehearsal](PHASE_C_JOINT_REHEARSAL.md). It keeps every original training split. The original forecast rule, default fitter and official evaluation stay unchanged. Each split gets its own constructor, references, evidence, schedule checks, coefficients, input scales and decision. A split missing required schedule evidence remains an abstention. No model is selected from its omitted predictions.

## What changed on the development panel

[Omitted trajectories](../output/orion-recovery-20261219/omitted-trajectories.pdf) · [Final development scores](../output/orion-recovery-20261219/domain-scores/summary.json) · [Locked models](../output/orion-recovery-20261219/domain/locked.json)

The baseline is the previously protected rehearsal. An event is omitted from its own fit. A separate full fit uses all training events. The comparison below uses the state feedback experiment plus the pulse experiment with the domain check. Each number is the average of issued forecasts within that row. Coverage changes make the T2 rows unsuitable for a direct before/after error comparison.

| Task | Earlier coverage | Revised coverage | Earlier mean NMSE | Revised mean NMSE | Worst revised NMSE |
|---|---:|---:|---:|---:|---:|
| T2-hard | 0/16 | 8/16 | — | 0.107104 | 0.533467 |
| T2-easy | 4/16 | 8/16 | 0.007011 | 0.111753 | 0.725614 |
| CSTR-hard | 16/16 | 16/16 | 0.034077 | 0.007355 | 0.046709 |
| CSTR-easy | 16/16 | 16/16 | 6.42e-8 | 6.42e-8 | 2.30e-7 |
| Coupled basins | 6/6 | 6/6 | 1.25e-5 | 1.25e-5 | 2.51e-5 |

**Compare the same events.** Among the original 42 issued forecasts, 11 improved, 30 were unchanged and one worsened. Their mean NMSE fell from 0.013651 to 0.003472. All 12 added forecasts are T2 events. Across all 54 issued forecasts the mean is 0.034604. There were zero failed rollouts, 16 abstentions and 21 verified pathway reviews across full and fold models. The complete-coverage, mean-at-most-0.10 and mechanism-review rule still passes three of five tasks. Successful forecasts with recurring feature errors continue to carry warnings. Neither T2 task passes.

**CSTR-hard.** The first input-only curvature experiment lowered training errors but increased the worst omitted error from 0.314431 to 0.402852 and the mean to 0.040402. After inspecting that result, we tested interactions with the evolving predicted state. All four warning cases independently selected the cross terms. The largest error is still train_010, a negative jacket-feed temperature excursion. Its fold lacks an isolated cooling pulse of this amplitude. The revised model gets closer to the low plateau, with NMSE 0.046709. Train_001 rose from 0.002729 to 0.002992. Four forecasts in the originally accepted unflagged fold stayed identical. Events with missed extrema fell from seven to five. The all-training fit improved from 0.006541 to 0.000911, with worst training event error falling from 0.017788 to 0.002561. Its local sensitivity check passed conditional on the selected equations.

**T2-hard.** All three eligible fitting sets selected an extra lag of the rare administered input. In the notation of this fit, the insulin balance contains $a u+b z$ with $\dot z=k(u-z)$. This lets the effect change after onset and after shutoff. The unchanged parent failed the required contrast or termination checks. Searching gain blocks alone did not resolve it. A strong mean score was insufficient. The first revised fit produced six forecasts, two insulin-domain failures and a wrong local meal sign in the full fit. The additional gain projection restored the local sign and produced eight forecasts. The two other folds lack required excitation. On T2-easy the newly supported fit instead selected the original equations. Its four previously issued forecasts are identical. Training coverage and the contrast check do not establish the accuracy of extrapolating to large pulses.

## First two experiments

The **projection** experiment asks whether we can recover additional forecasts by solving a block of gains jointly, and whether curvature of a common input drive improves flagged scalar fits. The **feedback** experiment follows the failures seen in the first experiment. It reopens the gains for the rare input problem and replaces the input curvature menu with a state feedback menu in the scalar problem. Both use the same baseline. The second comparison is exploratory because we had already inspected these training folds. The two policies have different computation costs.

### When a forecast was withheld despite an informative input pair

1. Authenticate the source choice, coverage, public training rows and constructor identities. Among candidates with a required rare input and an informative mandatory contrast, take the widest structurally affine parameter block, breaking ties by constructor ID. The graph test accounts for the entire discrete rollout. Never infer joint linearity just from individual linear terms in an equation.
2. Include the unchanged constructor. For each distinct supported input and differential output pair, try adding a filtered copy with a free signed gain. Include a direct term if missing. The initial lag scale interpolates between the sample interval and the horizon. Check the public graph, input support and pooled structural bound before fitting. Start with the constructor's own coefficients.
3. For fixed other parameters, form exact affine response columns by finite displacements and verify their reconstruction on the resulting rollout. Whiten by SVD, with a small ridge against cancelling columns. Use constraint exchange to add violated sampled domain constraints to the convex quadratic problem. Search log rates by factors of two then square roots of two, re-solving the gain block after each change. Score mean post-initial standardized squared error with equal event and target weights, plus the registered contrast shape residuals.
4. Reopen all free coordinates using analytic rollout sensitivities, a soft interior domain penalty and a quadratic penalty on scaled moves from the projected start. Use the projected start and one deterministic displacement backtracked in output space. These are two local checks around the same anchor. They cannot establish a global optimum. Require both solvers to stop normally and agree within the existing 5% relative plus $10^{-8}$ absolute tolerance on training NMSE, objective and replay score. Inspect the actual terminals. A good intermediate vector cannot rescue a budget stop.
5. In the feedback experiment, after agreement, re-solve gains separately at the rates of each terminal. For a positive target without a supplied offset, reserve 90% of the lowest measured training level as a sampled lower margin. This experimental margin can discourage a valid excursion below all training values. This fitting preference makes no guarantee on new inputs and adds no public requirement.
6. For an external input with a required path, look for at least two informative isolated training events with nonnegative input differences and a common signed dominant output excursion. Try this sign on the first nonzero local gain. With $A,B,C,D$ the continuous state and output Jacobians, the successive coefficients are $D,CB,CAB,CA^2B,\ldots$. Only use coefficients independent of operating state and input. Scale by the input-to-output standard deviation ratio and the sampling interval raised to the derivative order. Impose a small signed margin ($10^{-5}$) on the gain update, then recompute the actual coefficient and check agreement with the linear prediction. A finite-duration excursion cannot prove the onset sign. Inverse responses are possible. The separately reviewed scientific direction labels never enter the solver.
7. Require agreement again after projection. Use the unchanged rollout, interval, input, sensitivity, forecast and warning checks and initial-only replay before comparing eligible models by mean training NMSE. There is no accepted incumbent on this branch. A restricted start is diagnostic, without a promise to preserve its per-event losses.

### When an accepted scalar forecast carries a recurring error warning

Run an unchanged-equation conditional control. Preserve the fitted rates, and make all additions nested by setting their coefficients to zero initially. Respect graph eligibility and skip unsupported roles. Use only the current complement to center and scale the inputs and state.

* **Projection** estimates a common drive from isolated input excursions. It considers squared and cubic bounded curvature of the drive, its low-pass memory, a transient interaction, and a combined form. The unchanged and input-driven versions solve a conditional convex problem with a mean loss and an epigraph for the worst event.
* **Feedback** uses $z=\tanh((y-\mathrm{center})/\mathrm{scale})$ for the model's evolving scalar state. Add $z^2,z^3$ and, in a second variant, $z\tanh((u_j-c_j)/s_j)$ for the direct inputs. The model can respond differently to the same forcing as the predicted state changes. No future observed state enters prediction. These gains affect future dynamics nonlinearly. Use bounded optimization with analytic sensitivities on the original gains and new terms. Penalize mean event loss and the Euclidean norm of the event losses to emphasize large errors.

Both starts must pass the original event and output caps, retained reversals, input responses and domain checks. A challenger must lower **both mean and worst training error** to displace an incumbent. Rank eligible alternatives by $0.75\,\mathrm{mean}+0.25\,\mathrm{max}$, then by parameter count and name. These safeguards apply to fitted events. They cannot rule out a regression on a new intervention.

## Follow-up on pulse response

The follow-up reads only the original training archive and the sealed feedback choices. It revisits newly recovered models carrying a warning. Identify at least three distinct positive heights with the same normalized waveform, matched reference, zero driver in that reference, and no changed auxiliary. For each downstream differential target, stack observed changes from that control as rows of $D$, and collect pulse heights in $a$. The residual after projecting each time sample onto $a$ measures the departure from proportional response. Its mean square after normalization is a lower bound for a response **restricted to proportional changes against that control**. This diagnostic has no exclusion authority for an unrestricted ODE. Try a revision when this error exceeds $10^{-4}$. In the T2-hard fold with the two largest doses omitted, glucose and insulin scored 0.01444 and 0.00978. With 30, 60 and 90 g pulses, insulin peaked at minutes 111, 106 and 101. A linear time-invariant response from identical basal conditions would only rescale the pulse response.

Pass the normalized forcing through four successive first-order filters with a common timescale set to one third of the median observed response delay, floored at one sampling interval. Compare adding the second through fourth filter outputs with adding both those terms and their squares. Freeze the parent and rates. Verify joint affinity of the added gains before solving. Protect the reference on individual event errors, signs, adequate contrasts, domains, retained reversals, mean and worst-event errors. All decisions are made on each fitting complement. Large-amplitude performance is evaluated afterwards.

| Development experiment | Issued T2-hard | Failed rollouts | Issued mean NMSE |
|---|---:|---:|---:|
| Projection only | 6/16 | 2 | 0.028917 |
| Feedback and low-level margin | 8/16 | 0 | 0.135920 |
| Add pulse terms without synthetic checks | 7/16 | 1 | 0.039302 |
| Require the observed margin on synthetic pulses | 8/16 | 0 | 0.135920 |
| Require a domain reserve on synthetic pulses | 8/16 | 0 | 0.107104 |

The unguarded pulse revision failed on train_005. We therefore added synthetic checks at 1.25, 1.5, 1.75 and 2 times the largest pulse in each fitting group, reusing only training initial values and forcings. These carry no response labels. Requiring 90% of the training minimum on those synthetic runs left no confirmed correction. Solver failure does not establish infeasibility. Capping that reserve at 0.02 training standard deviations produced accepted quadratic corrections on all three supported fits. This checks four sampled pulse trajectories, with no guarantee between pulses, between samples or outside that range. The guard is an exploratory numerical policy.

The confirmed full fit achieved 0.049168 training NMSE, against 0.061236 for the new linear lag control. It remains weakly constrained. On the eight identical omitted events, mean NMSE improved by 21.2% over the feedback fit. For the 150 g event, the insulin peak moved from 452 at minute 70 to 495 at minute 83, versus the observed 583 at minute 95. The model misses the early shoulder and the late recovery. At minute 300 it predicts insulin 7.99 against 22.62 and glucose mass 141.42 against 170.60. Glucose peak timing also got worse. It moved from minute 65 to 75 against an observed 60. Seven of eight issued T2-hard events still have a flagged feature discrepancy. The T2-easy fold did not qualify for the added correction. Its largest meal is now the worst issued event across the panel.

These revisions were developed after inspecting earlier versions on the same training folds. Treat the improvements as diagnostic. The [independent structural analysis](PHASE_C_STRUCTURAL_ASSESSMENT.md) can settle some input requirements. It does not determine an accurate response law. Before freezing, confirm the policy prospectively on fresh training interventions and retain the original missing-evidence abstentions. Official validation and test observations remain closed.

## Replay

Run from the repository root with the original sealed rehearsal available locally. The fit command needs only the training complement for each decision. The score command verifies the complete set of locks before reading omitted observations. Its pathway audit has no way to alter those choices.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
source_dir=output/protected-rehearsal-20261217/rehearsal
dest=output/orion-recovery-20261219
for policy in projection feedback
do
  python -m scripts.run_recovery_panel --workers 6 --policy "$policy" \
    --source "$source_dir" --root "$dest/$policy" || break
  python -m scripts.score_recovery_panel --source "$source_dir" \
    --root "$dest/$policy" --out "$dest/$policy-scores" || break
done

for study in free level domain
do
  options=()
  if [[ "$study" != free ]]; then options=(--stress "$study"); fi
  python -m scripts.run_pulse_revision_panel --source "$source_dir" \
    --parent "$dest/feedback" --root "$dest/$study" "${options[@]}" || break
  python -m scripts.score_recovery_panel --source "$source_dir" \
    --root "$dest/$study" --out "$dest/$study-scores" || break
done
```

Repeat the commands to resume. Training projections, optimizer terminals, decisions and scores are checkpointed. Changing the policy, input archive, implementation or numerical environment requires a separate output path. A failed rollout, a withheld forecast and a warning are separate outcomes. An issued-only error is conditional on forecast availability. Compare errors on the same events when coverage changes.
