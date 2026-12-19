# When an intervention settles a mechanism question

18 December 2026 · [Training report and curves](../output/structural-assessment-20261218/replay/REPORT.html) · [Earlier resolution study](PHASE_C_RESPONSE_RESOLUTION.md) · [Orion’s refit audit](PHASE_C_REFIT_OPPORTUNITY.md)

**For CSTR-hard the model must respond to feed concentration.** We can determine that from fitting events alone. The remaining questions concern the response's magnitude, timing and mechanism. Detailed trajectory comparisons can help with those questions. A second statistical vote on whether this input can be omitted is unnecessary.

## A concrete example

In split 3, the fitting runs train_004 and train_001 share their initial observations, hidden preparation, feed temperature and jacket-feed temperature. Their feed concentration histories differ. At time 22 the temperatures were 357.040 and 376.965 K. A deterministic model ignoring that input would have to return the same temperature for both runs. Even the midpoint misses by 9.963 K.

Another pair provides more information. At time 12 in train_004 and train_003, the **current** feed concentrations were both 1.0 but temperatures differed by 15.583 K. The input's history matters. The measured temperature itself could store that history. The result leaves both direct effects and effects mediated by hidden states open.

The previously discussed train_000 and train_002 are separate events in the same split, reserved before fitting. At time 9.3 their temperature difference was −10.979 K. All eight forecasts without a feed concentration path predicted exactly zero difference. The two forecasts surviving all three input checks predicted −11.949 and −11.922 K. The error in magnitude remains measurable.

## How the screen and the probabilities fit together

Let A denote the events available for construction and fitting and B the other events in this training split. We work conditionally on the fitted candidate list, including starts, recoveries and explicit fallbacks. Both parties to a contrast must be in A for that contrast to affect eligibility. The test examines every input and target. No named task, channel, event or time enters the decision.

1. Check the recorded inputs, ancillary signals and initial values. Require a common time grid within a pair, known interpolation, identical fixed quantities, shared coefficients, deterministic initialization from matching information and a unique causal solution. A trajectory-specific unknown initial value, another distinguishing signal through the comparison time or an unknown preparation invalidates the corresponding deduction. If two identical supplied histories already disagree beyond the allowance, review the preparation or data before drawing conclusions.
2. Find runs differing in one input schedule. Other input schedules must match throughout and supplied auxiliaries through the witness time. For a target with observations $a,b$, any common prediction $z$ satisfies

   $$
   \max(|z-a|,|z-b|)\ge |a-b|/2.
   $$

   This follows from the triangle inequality and is tight for a freely chosen common value. If the right side exceeds the permitted per-reading error, the target needs a path from the changed input. If the current input values also coincide, the path must pass through a differential state, which may be the target. This second result assumes explicit first-order equations and algebraic outputs with no other access to the past.
3. Verify the equations, initial dependencies and transitive paths in each candidate. Restrict the graphs to those able to transmit each required change. Retain potential paths even if a fitted coefficient is zero. Flag inactive fitted input use for review. An empty set calls for expanding the model family. Missing evidence for a requirement leaves the question open.
4. Apply the historical probability model on B to the surviving list. With $G_m(A)$ the zero-or-one eligibility flag and $\pi_m$ the original candidate mass, use

   $$
   w_m(B\mid A)=
   \frac{G_m(A)\,\pi_m L_m(B)}
        {\sum_j G_j(A)\,\pi_j L_j(B)}.
   $$

   Compute in log space after restriction. Conditional odds between surviving candidates keep their original prior ratios. A structurally required input has total weight one if every survivor uses it. We report **required under the stated assumptions** and leave the competing log odds undefined. A claim shared by every candidate in the absence of a proof has no represented rival.
5. For a forecast of event $j$ in B compute the weights using only $B$ excluding $j$. Score the resulting mean trajectory at every post-initial observation. The no-update comparison uses only the restricted prior. The reserved contrasts in the report are descriptive checks after freezing the screen.

**Scope of the guarantee.** A true graph meeting these premises and pointwise allowances cannot fail the path test. This holds simultaneously across the searched pairs by logic. The converse fails. A graph with a path may have the wrong functional form or a poor coefficient estimate. The allowance defines the sensitivity of a necessary-condition test. Passing does not certify any uniform residual bound. With unbounded noise or unknown event-specific forcing the hard conclusion need not hold. A noise model or a simultaneous confidence bound would then be needed.

The previous additive Gaussian discrepancy allowed independent error paths on different runs, even under the hypothesis that the model must respond identically. Those paths could absorb an intervention and favor a smooth but large error. Here we restrict the candidate class using A and compute a **conditional** Bayesian comparison on B. This procedure does not estimate the probability of an unknown scientific law being true. It also avoids counting a contrast in B twice. The full and window likelihoods are separate analyses.

## Results on the archived training splits

We replayed the historical 120 discrepancy laws and both priors. The screen uses the earlier relative allowance of 1% of the fitting scale per output. For CSTR-hard this is 0.0534–0.0660 K. No independent observation noise was added.

| Input | Smallest across splits of the strongest omission bound | Smallest bound for a current-only response |
|---|---:|---:|
| Feed concentration | 9.963 K | 7.792 K |
| Feed temperature | 6.917 K | 4.245 K |
| Jacket-feed temperature | 5.243 K | 5.210 K |

The largest half-gap before any supplied histories separated was $2.13\times10^{-10}$ K. All twelve omission conclusions therefore hold for any common allowance from $10^{-9}$ through 5 K. All twelve history conclusions hold through 4 K. This sensitivity check matters because the numerical trajectories have tiny pre-intervention differences.

Of 96 CSTR-hard forecast entries, 4, 4, 2 and 2 survived across the four splits. All 84 excluded entries came from deliberate diagnostic edits, including their refits or fallbacks. All original unedited entries survived. The 96 entries include repeats. None of the other 296 entries in assessed splits were excluded. In CSTR-easy a supplied concentration can change alongside the input. In T2-easy several auxiliary histories can also change together. Two earlier T2 reversals remain unresolved.

| CSTR-hard · 16 reserved events | Eight windows | Full series |
|---|---:|---:|
| Original comparison including deliberate omissions | 0.28630 | 0.42204 |
| Enforce feed concentration response alone | 0.19716 | 0.23422 |
| Enforce feed temperature response alone | 0.25610 | 0.36566 |
| Enforce jacket-feed temperature response alone | 0.24863 | 0.35429 |
| Enforce all three responses | 0.13212 | 0.13213 |

The score is mean event RMSE normalized by the fitting scale. Smaller is better. The retained prior alone averaged **0.13209**. The main gain here comes from screening deliberate omissions. This comparison cannot establish an improvement over the original unedited fitted equations. Twelve of these 16 events belonged to splits previously marked diagnostic only. On the other four, the full-series score changed from 0.29400 to 0.09292. The worst screened event across all four splits still scored 0.56074.

The historical 20 splits comprise 11 assessed, seven without forecasts and two with only one reserved event. We preserved every abstention. Across the 40 scored training events, mean full-series error went from 0.25035 to 0.13439. Excluding the 12 diagnostic events gave 0.15848 to 0.12975. The other panels' predictions were unchanged. Splits share fitting events. These are retrospective results and no independent study of generalization. No fitter, benchmark, prompt, validation decision or test data changed.

## When full time resolution helps

We also tested an explicit way to model omitted dynamics. Each of 20,000 paired draws used two pulses of amplitudes 1 and 3, one of 27 systems and three fallible statements about direct response, memory and saturation. Each statement had an 80% chance of being correct. Each event had 64 post-initial samples. Correlated Gaussian discrepancy paths shared a law across events. The independent sensor noise was zero.

The original dynamics are $y=du+gx$, $\dot x=k(f(u)-x)$, with a linear or saturating drive. A second family inserts $\dot z=k(f(u)-z)$ and uses $\dot x=k(z-x)$. Independently we replaced the saturating drive $2u/(1+u)$ by $2u^2/(1+u^2)$. These alternatives preserve the three coarse claim labels. The expanded likelihood averages over the four combinations, drawing **one shape for the whole system**. Unchanged equations retain the same total prior mass. This is an explicit sensitivity analysis with supplied candidate families.

| True equations | Original · 8 windows | Original · full | Expanded · 8 windows | Expanded · full |
|---|---:|---:|---:|---:|
| Original family | 0.02179 | 0.01294 | 0.02335 | 0.01448 |
| Extra hidden state | 0.05003 | 0.06841 | 0.02533 | 0.02255 |
| Changed saturation | 0.02271 | 0.01356 | 0.02313 | 0.01411 |
| Both changes | 0.05261 | 0.06817 | 0.02470 | 0.02165 |
| Equal mixture | 0.03678 | 0.04077 | 0.02413 | 0.01820 |

Brier score is the mean squared error of statement probabilities. In the extra-state scenario expansion reduced the full-series score by 0.04586 with paired standard error 0.00095. On the 10,089 draws where the added state actually changed the observations, errors among decisions at 95% confidence or higher fell from 2,432/23,755 (10.24%) to 148/24,703 (0.60%). Under the original dynamics expansion slightly worsened the score. The equal mixture matches the expanded prior. Standard errors group all shapes and claims from one draw together. Calibration under the assumed prior cannot guarantee calibration on each fixed case.

Under the true joint law, the expected Brier gain from more detail equals the expected squared change in the conditional probability, as [derived previously](PHASE_C_RESPONSE_RESOLUTION.md). If the initial evidence settles the claim, this gain is zero. If a plausible hidden process is missing, finer measurements can amplify error. Keep exact deductions fixed. Use disagreement between resolutions to investigate the competing families before revising an unresolved specification.

## Reproduction

The historical archive requires the pinned source snapshot. New analysis scripts run from this checkout. Each fold and the simulation have sealed checkpoints. Repeating the command verifies the same result.

~~~bash
source .venv/bin/activate
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
snapshot="$PWD/output/nonlinear-search-20261218/versions/b4a30367"
out="$PWD/output/structural-assessment-20261218/replay"
mkdir -p "$snapshot"
git archive b4a30367 src/autoformalism scripts | tar -xf - -C "$snapshot"
PYTHONPATH="$snapshot/src:$snapshot:$PWD" PYTHONSAFEPATH=1 PYTHONDONTWRITEBYTECODE=1 \
python -m scripts.run_structural_assessment --root "$out" \
  --archive output/specification-search-20261218 \
  --source output/protected-rehearsal-20261217/rehearsal \
  --orion output/orion-matched-20261218/fit \
  --previous output/compensation-rehearsal-20261217/verified \
  --calibration output/assessment-calibration-20261218/verified \
  --resolution output/bayesian-resolution-20261218/replay
PYTHONPATH=src:. python -m scripts.report_structural_assessment --root "$out"
~~~

The original and resumed result digest was `29d7eed4c38d0395c252b3132ff59c0820eab9354c2497b6a9ef8aa8744a3661`.
