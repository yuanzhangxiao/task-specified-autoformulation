# When a target drives an unobserved state

26 December 2026 · [Study plan](PHASE_C_FEEDBACK_PATHS_PLAN.md) · [Algorithm](PHASE_C_FEEDBACK_PATHS_METHOD.md) · [Parent replay](PHASE_C_ROUTE_REPLAY.md) · [Original pilot](PHASE_C_NINE_SYSTEM_TRANSFER.md)

**Keep a place for both sources of ideas.** Explicitly trying feedback helped on seven of nine systems. Adding Qwen gave the lowest mean error. Its two wins tell different stories. On the laser, the two halves independently gave the same interpretable equations. On the epidemic, an equation with no incubation stage predicted much more accurately than the alternatives. The admission test was weaker than the public requirement.

This was one registered revision, using only public training data from the nine clean, named, difficult systems. The earlier results and the public system descriptions were known. The two halves measure performance on new events in familiar systems. They cannot measure transfer to unseen systems or replace validation and test results. The frozen method remains unchanged.

## What was allowed?

The earlier result concerned **16 selected hidden-state equations** across nine full fits. None took a target as an argument. The graph language already permitted dependence on targets. For example the previous binocular model used the other percept in each percept's rate equation. The observed target is simulated from its measured start. Supplying its subsequent measured values would change the problem.

The original pilot deliberately ran the deterministic constructor with a supplied formal reading. It measured what the existing automatic search could transfer with no new language-model proposals. In this comparison the input-driven control restricts the new hidden rates to supplied signals and their own state. The two other policies allow targets and other hidden states in those rates. All three allow measured-to-measured dynamics. The graph language also allows an explicitly supplied auxiliary series on the right-hand side. An unavailable intermediate has to be modeled.

| Selected full fits | Input-driven F | Coupled D | Hybrid H |
|---|---:|---:|---:|
| Systems with an active target → hidden rate | 0/9 | 8/9 | 6/9 |
| Hidden rates driven by one or more targets | 0/16 | 9/10 | 6/11 |
| Systems with a direct link between distinct hidden states | 0/9 | 0/9 | 0/9 |

We measured active partial derivatives on fitted states. No direct link between different hidden states won, even though at least one such graph passed checks on each system. A physical identity does not follow from an active edge.

## What changed in forecasting?

Each fit used eight training events and forecast the other eight, then the roles were reversed. A third fit used all 16 events. Each rollout used its own measured target starts and permitted drivers, without subsequent resets. NMSE averages squared errors after time zero divided by the variance of that target on the fitting data. We averaged targets, events and systems equally at their respective levels. Each number below includes every requested event, including fallbacks.

| Training system | Original replay¹ | Input-driven F | Coupled D | Hybrid H | Where the H full model came from |
|---|---:|---:|---:|---:|---|
| A1 Glycolysis | .089911 | .089881 | .026176 | .026176 | Deterministic transfer |
| A2 Inhibitory reaction | .041250 | .048924 | .031229 | .031229 | Deterministic feedback |
| A3 Josephson junction | .322075 | .323532 | .000096 | .005296 | Deterministic feedback |
| A4 Respiration | .250550 | .227513 | .214370 | .227513 | Retained parent |
| A5 Schnakenberg reaction | .003108 | .003379 | .000678 | .000678 | Deterministic transfer |
| A6 Laser | .012851 | .014081 | .000454 | 2.79 × 10⁻¹⁶ | Qwen |
| A7 Binocular rivalry | .075063 | .068080 | .025453 | .069550 | Retained parent |
| A8 Epidemic | 1.689164 | .766569 | .912303 | .022462 | Qwen |
| Chemotaxis | .969857 | .903471 | .973302 | .973302 | Deterministic parallel effects |
| **Mean omitted-event NMSE** | **.383759** | **.271715** | **.242673** | **.150690** | |
| Median across systems | .089911 | .089881 | .026176 | .026176 | |
| Mean after grouping related systems² | .465917 | .322940 | .292548 | .173344 | |
| Omitted outcomes produced by eligible ODEs | 112/144 | 141/144 | 140/144 | 143/144 | |
| Worst individual omission | 6.308095 | 4.002614 | 4.002614 | 3.947275 | |
| **Reconstruction with all 16 events** | .297733 | .171904 | .161343 | .106220 | |

¹ The corrected historical export reproduced 264 available curves exactly and restored the missing 24 from the original numerical routes. Its historical effort differs. Among the 144 omitted events it used 14 numerical references and 18 persistence forecasts. The three new policies used 3, 4 and 1 persistence forecasts respectively. All 432 new full-fit curves came from eligible equations. Eligibility permits a scientific review. It cannot certify the claims in the text.

² Grouping A1 with A5 and A2 with A4 yields seven groups. This grouping is used only when reporting scores.

**Sensitivity.** D improved on F in seven systems and lost in two. Removing A3 reverses the mean difference from −.02904 to +.00776. H improved on D in two, tied in four and lost in three. Removing A8 reverses that mean difference from −.09198 to +.00775. Both directions of the split favored H on average, with a larger gain in one direction. H improved on F in six systems, tied in one and lost in two. The H minus F mean stays negative when removing any one system. Events within one system share parameters. These are descriptive comparisons with no independent-replication claim.

## What Qwen did, and what it cost

The original construction parent was shared. For each of the 27 assignments every policy had **20 fitting slots** including failures and repeated starts. Each slot had at most 36 optimization points and three final numerical checks. F tried ten input-driven families at two starts each. D kept eight F slots and allocated twelve to coupled graphs. H kept the first twelve D slots and offered up to eight remaining slots to Qwen. Invalid or duplicate suggestions left the corresponding D slots in place.

Qwen3.8-27B received only the public task and channel roles, once per seed. It proposed physical hypotheses, hidden-state roles and signed processes in a restricted grammar. The fitter chose continuous coefficients and shared starts. Qwen made three separate readings of the public text per system, retained as checks with matching quotes and agreement by at least two readings. They did not rank the models. The same public-only replies were available to all three assignments. No benchmark names or expert audit labels enter numerical nomination or ranking.

| Fitting effort | F | D | H |
|---|---:|---:|---:|
| Charged slots | 540 | 540 | 540 |
| Slots passing numerical and formal checks | 521 | 517 | 489 |
| Initializer points | 5,400 | 5,400 | 5,400 |
| Whole-trajectory optimizer points | 13,932 | 13,749 | 13,461 |
| Further checks | 1,076 | 1,066 | 1,054 |
| Charged fit CPU seconds, rounded | 340 | 390 | 387 |

Of 36 graph proposals, 24 entered fitting, two were duplicates and ten failed graph construction. Five repeated a process up to sign, three applied a nonlinear operation to a constant, one lacked the required input path and one had an invalid incidence. Across all three assignments 110 of the 144 Qwen fitting slots passed checks. Six won, the same two graph proposals on both halves and on the full fits. The 63 calls including interpretation used 110,033 reported tokens and 556 seconds of provider time. These costs are additional. The matched comparison controls fitting opportunities. It does not equalize total cost. Reusing identical starts gave 1,008 actual fits across 1,620 charged slots.

On A3, A4 and A7 every half in which H lost to D had displaced the winning D slot. No Qwen equation won on those systems. On A8 both D winners remained available to H. H beat D on all 16 A8 omissions. On the 13 where all three matched policies delivered a qualified ODE, H scored .02042 versus D's .61386. The large improvement therefore persists after removing the three D persistence substitutions. This subset check is descriptive.

## Reading the fitted mechanisms

### The same hidden dynamics recovered three times

On A6, Qwen proposed a pumped population and a photon gain proportional to the product of that population with photon number. The fitted equation included two opposing contributions to the hidden rate. Combining them and measuring the hidden state \(W\) in units of photon gain gives, with \(P\) the measured photon number and \(p\) the supplied pump,

\[
 \dot P=(W-\gamma)P,\qquad
 \dot W=a p-bW-c P W.
\]

Every component of \((a,b,c,\gamma,W(0))\) lay within \(7.1\times 10^{-8}\) of \((1,0.2,1,1,1)\) in both half fits and the full fit. The stored gain itself varied with the arbitrary scale of the hidden state. The pump builds the hidden state, that state amplifies the photon signal, and amplification depletes the state. This is structural agreement across independent fits to the same public problem. It does not identify a unique physical coordinate.

The deterministic search also found meaningful structure. On A5, after rescaling, the full fit gave approximately

\[
 \dot X=0.24-X+X^2Z,\qquad
 \dot Z=u-X^2Z,\qquad Z(0)\simeq0.512747.
\]

The residual hidden decay coefficient is about \(3.15\times 10^{-14}\). The transfer term cancels in the sum. Full-data NMSE was \(2.72\times10^{-15}\), yet the two half fits chose a bilinear transfer and a Hill transfer. Excellent full-data reconstruction alone cannot tell us how reliably a function is identified.

### A forecast can improve while a requirement fails

In the full A8 fit, Qwen's name for its latent suggested incubation. Scaling the stock \(S\) to balance the interaction with infectious fraction \(I\) exposes what the equations actually do,

\[
 J=0.440575\,uIS,\qquad
 \dot S=-J-0.00024607S,\qquad
 \dot I=J-0.164397I,\qquad S(0)=0.565686.
\]

Contact level \(u\) changes the infectious rate immediately. A stock that declines with transmission can represent depletion. No incubation state stands between the flow \(J\) and the infectious compartment. This bypass held on all three fits. Two readings quoted the timing requirement correctly but encoded only the existence of a hidden relay. They missed the exclusivity implied by “only after”. The stronger path audit identified both a relay and a direct route.

At the end of the four matched contact ramps the immediate changes in the hybrid were 14.2–14.9 times the observed magnitude, though small in absolute units. For a contact increase to 1.5, the response at the end of the ramp was .00014841 versus .00001030 observed. The later peak difference was close at .07630 versus .07798 observed. The equation itself establishes the bypass. The timing error is corroborating evidence. These data do not prove a particular replacement law.

### Separating a search failure from a selection failure

These observations concern the saved full-training alternatives, with no changes to the chosen models or new forecasts.

- **A1 and A2.** A1 retained a shared transfer from a nonnegative stock into the measured pool. For A2 the normalized iodide and hidden rates now contain \(-3.110512z\) and \(+0.964852y\) respectively. The observed target drives a hidden inhibitory response. The precise chemistry remains open.
- **A3.** A voltage-driven state with very weak decay and a restoring contribution fixed the sign of the late contrast. The observed difference was −.17562, F gave +.00641, D −.17858 and H −.17333. A leaky integral of voltage need not be a physical phase.
- **A4.** The coupled roster included an explicit joint consumption model. It fit at .36755 versus .19987 for the selected system. A proportional common sink in the latter is algebraically possible. Oxygen identity is unresolved.
- **A7.** D restored inhibition in both directions. Its right-side hidden loop still amplified its own percept. Another D graph satisfied both direct inhibitory signs and both negative two-edge feedback signs on the observed range. Its full fit scored .04389 versus .02236 for the D winner. Three Qwen starts also showed those four signs, with best fit .57995. H retained the original parent with an excitatory right-to-left effect. Checking only the two quoted cross-sign claims would favor an alternative within H's tolerance, yet that alternative has two positive private loops. The sampled signs alone cannot establish the complete adaptation mechanism.
- **Chemotaxis.** Both D and H chose the same model. After subtracting the zero-stimulus control, the 100 µM step produced −.10691 at 75 s versus −.32680 at 60 s observed. The forecast overshot on recovery and ended at +.09286 instead of near zero. The model has opposing terms but gets the response and settling wrong.

The hybrid matched the directions of all 12 strongest single differences and both signs of all seven strongest reversals on full training. Three additional checks lacked a comparable pair. These examples show why matching directions is insufficient for scientific approval.

## Decision and reproducibility

Retain target-driven and hidden-to-hidden dynamics in the graph language. Keep Qwen as a source of hypotheses. Treat the two strongest wins differently when discussing mechanisms. The next controlled change would be to preserve at least one candidate per distinct feedback or mediation hypothesis and distinguish an explicit prohibition of bypasses from a mere request for a path. This is a proposal for a future study. This run stopped at its registered limit.

The numerical search branches on channel roles, graph structure and fitting evidence. The scientific review uses public names after the choices are fixed. The bounded procedure covers one or two differential targets, at most two new latent states and twelve processes, with a common hidden preparation and known forcing. Neither this vocabulary nor the interpretation has been established for arbitrary tasks. No hidden generator was used to judge the equations.

- The [plan](PHASE_C_FEEDBACK_PATHS_PLAN.md) and public invitations were committed in `df401e2d`, ordered export in `97fb2c03`, fitting and scores in `a41d9e7a`, and the viewer in `d7485a0b`.
- Reversing schedule order reproduced the exact forecast digest. Resuming from the saved replies reproduced the fit, issue and score digests without new requests.
- Orion independently recomputed 1,152 event scores and 1,280 target scores. Maximum difference over 3,048 numerical comparisons was below \(9\times10^{-16}\). The 19 selected full replacements correspond to 15 distinct fitted models. Independent DOP853 integration on all 240 associated schedules agreed within \(5.07\times 10^{-5}\) fitting standard deviations at the sample level. The remaining eight full selections retained previously checked parents. All 26 polynomial re-expressions common to the independent reader and the viewer agreed to \(1.8\times10^{-15}\) in their coefficients.

### Local replay using the preserved training artifacts

Run in the study environment from the project root. The sealed pilot, exported parents and verified Qwen journal are local experiment inputs. They are excluded from version control. The commands below verify and reuse the existing journal. They never submit a provider job.

```bash
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH=src:. PYTHONHASHSEED=0
export OMP_NUM_THREADS=1 OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1
export VECLIB_MAXIMUM_THREADS=1 NUMEXPR_NUM_THREADS=1
pilot=output/orion-expansion-pilot-20261226
replay=output/orion-route-replay-20261226
study=output/feedback-paths-20261226
batch=63a6669e4b96a216e559d980451d1244df2922206e3db78a18675a5ed5b5d0ca
offers=ef73c06c507973200ae009ef584d68665b4079a512a8b66569f1169b1ee06f6e
fits=f0ab5f7c147ae72fae45b82be28bf8c22bdf64b31515ec4dcf07278609f7a9fd
issued=d7d93e3cfa60d1a6e40d4c1ceea94a12c64dcd0f5ea9438aa87f37d8179a7270
scores=9efde116714de04ced2b35dd70bbb7ec5a5643b57e60f3b7232b2356ef43ea22
python -m scripts.feedback_paths.campaign "$pilot" "$study" --collect "$batch"
python -m scripts.feedback_paths.trials "$pilot" "$replay" "$study" --workers 3 --offers "$offers"
python -m scripts.feedback_paths.issue "$pilot" "$replay" "$study" "$fits" --workers 3 --verify
python -m scripts.feedback_paths.score "$pilot" "$replay" "$study" "$fits" "$issued" \
  --groups '{"A5":"A1","A4":"A2"}'
python -m scripts.feedback_paths.exhibit "$pilot" "$replay" "$study" "$scores"
```

Open `REPORT.html` in the study folder. The viewer defaults to the largest improvement and can jump to the largest loss. Use the outcome selector to switch between omitted and full fits. Inspecting an alternative changes the equation display only. `systems.csv` contains the 36 system-by-cohort summaries. `events.csv` repeats event scores for each target, so aggregate the target column within each event first. `slots.csv` includes failed trials and marks the retained parent option separately. Count only charged rows for fitting costs. The independent scientific review is in `output/orion-route-replay-20261226/independent/REVIEW.md`.
