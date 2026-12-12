# What the constructor received and decided on four tasks

Audit of commit `82e72c4` · December 12, 2026 · [Equations, fits and validation curves](../output/automatic-construction-20261212/REPORT.html)

**The program built equations and chose models automatically within three families that we designed.** How much of the graph it constructed varied sharply by task. In CSTR-hard it tried different numbers of hidden states and different inputs for each. In the basin experiment all 12 fits had the same graph. In T2 we supplied a machine-readable interpretation of the pathways before the constructor ran.

| Task | Training records × samples | Candidate equations or systems before the cap | Fully fitted | Distinct graphs fitted | Passed forecast checks | Training winner |
|---|---:|---:|---:|---:|---:|---|
| T2-easy | 16 × 301 | 24 | 12 | 7 | 4 | `t2-easy-06` |
| CSTR-easy | 16 × 301 | 73 | 12 | 9 | 12 | `cstr-easy-01` |
| CSTR-hard | 16 × 301 | 59 | 12 | 7 | 10 | `cstr-hard-01` |
| Coupled basins | 6 × 61 | 36 | 12 | 1 | 12 | `basin-03` |

The third column counts candidates after preliminary training calculations. The graph count groups fitted candidates with identical named right-hand-side dependencies, variable types and initialization rules, before dropping any fitted terms. Replacing \(x\) by \(x+x^2\) can change a model while preserving the graph. The counts come from replaying the training screens and checking the [recorded plan](../output/automatic-construction-20261212/plan.json) and [training decisions](../output/automatic-construction-20261212/frozen.json).

## What “supplied” means

There were three different ways to supply information.

1. **Public files.** The [launcher](../scripts/run_automatic_construction.py#L28) lists four task identifiers. For each it reads `specification.json`, `proposer_prompt.txt` and `train.json` from the [public release](../artifacts/phase-c-development-final-v2/public/). These already separate targets, external inputs, supplied auxiliaries and fixed quantities. The program does not have to infer which columns to predict.
2. **Additional files.** For T2 and both CSTR tasks the launcher resolves the task identifier to a corresponding Phase B profile. It loads [mechanisms](../configs/mechanism_eval/phase_b_v1/specs/), [target definitions](../configs/target_eval/phase_b_v2/specs/) and [directions of effects](../configs/mechanism_functional_v1.json). It checks the requirement text against the current prompt and translates older channel names. The [loader](../src/autoformalism/research/pathway_public_contract.py#L17) replaces the preliminary text parser's path list with paths derived from these records. A text match checks consistency. It does not demonstrate that the program inferred the interpretation independently.
3. **Rules in Python.** Developers chose the possible structures, how to add variables and how to rank candidates. No one entered a list of complete equations or fitted parameter vectors at launch. For example, [the T2 loop](../src/autoformalism/research/discovery_systems.py#L127) creates a new variable whenever a required path is marked delayed. A second loop explicitly writes its first-order ODE. This is what “we supplied a general rule” meant.

The launcher sends tasks with fixed quantities to the two-store constructor. Otherwise one target selects the scalar constructor and several targets select the coupled constructor. These routing assumptions work for this particular set. A new task with fixed quantities need not describe two water stores. No LLM, historical winner, reference score or simulator participates in this search.

### Who wrote the mappings?

The YAML in our discussion was an illustration. There was no such YAML file in the constructor's input. Its contents combined three different sources.

* The [mechanism builder](../src/autoformalism/rebuttal/phase_b_mechanism_specs.py#L125) branches on the task name. For named T2-easy it uses the first external input and the first target for one path, and the second and third targets for the other path. The code explicitly requests memory on the latter. The [build command](../scripts/build_phase_b_public_mechanism_specs.py) serializes these decisions.
* The [target builder](../src/autoformalism/benchmarks/phase_b_target_specs.py#L52) checks the family, the named variant and the literal identifiers `U` and `Uii`. Its [build command](../scripts/build_phase_b_public_target_contracts.py) serializes the contribution requirement. Both builders reproduce the six T2-easy and CSTR mechanism and target files byte for byte.
* The positive directions come from a [separate scientific rubric](../docs/FUNCTIONAL_MECHANISM_ASSESSMENT.md) introduced after earlier experiments. The word “regulates” alone does not establish a sign.

Thus the old pipeline automated building and using the records. Developers supplied the conversion rules. Repository history does not establish who originally proposed those rules or whether an outside agent helped. The [earlier staged proposer](../src/autoformalism/research/phase_c_inputs.py#L69) also received interpretations built from these files. Reinstating them alone would still leave the administered input without its own required path.

The [new experiment](PHASE_C_PROMPT_INPUT_REVISION.md) removes these files from construction and selection and reserves them for checking the result. Its parser still assumes a particular public prompt format.

## 1. T2-easy — turning a required delay into a new state

**Public inputs.** The [prompt](../artifacts/phase-c-development-final-v2/public/phase_c_dalla_man_t2_canonical_named_easy_rates_v1/proposer_prompt.txt) gives targets \(G_p,I,U\), meal rate \(r\), administered insulin rate \(u_I\), and supplied \(EGP,U_{ii},E,G_t\). The named mechanisms are meal contribution to plasma glucose and delayed regulation of disposal by plasma insulin. The prompt also calls for using supplied inputs to predict responses to new schedules.

**Additional interpretation.** The [mechanism file](../configs/mechanism_eval/phase_b_v1/specs/phase_b_dalla_man_t2_canonical_named_easy.json) and [target file](../configs/target_eval/phase_b_v2/specs/phase_b_dalla_man_t2_canonical_named_easy.json) produced these instructions, shown with current symbols.

| Recorded path | What the code did |
|---|---|
| \(r\to G_p\) | Try the meal rate itself or a filtered meal rate as a required term in the glucose equation. |
| \(I\to U\), delay required | Create an insulin memory and require it in the disposal equation. |
| \(U_{ii}\to U\), component | Subtract \(U_{ii}\) from observed \(U\) to fit the remainder. Add \(U_{ii}\) back with coefficient one. |

The last step is an extra modeling assumption in the constructor. A dependency alone would not specify its coefficient. The direction file also calls for positive effects of the meal and delayed insulin action. No record required a path from \(u_I\) to \(I\).

**Generation.** The program treats a target with a known additive component as algebraic and the other targets as differential. In the winning branch it traverses the three rows of the table, creates `autoM0` for the meal and `autoM1` for insulin, then writes

\[
\tau_M\dot M=\tilde r-M,\qquad
\tau_A\dot A=\tilde I-A.
\]

The tildes denote scaling learned from training. The initial memory values equal the scaled driver values at time zero. \(G_p\) and \(I\) start at their observed values. \(U\) needs no separate initial value. In the direct-meal branch there is only one memory, for insulin. More complex memory chains or a new biological compartment were outside this search.

**Choosing the extra arrows.** For each differential target \(y\) the code assumes \(\tau\dot y=L-y\). For each of four trial time constants it estimates \(L\) as \(y+\tau\dot y\) from training samples and fits small sums by least squares. For \(U\) it instead fits \(U-U_{ii}\). The code varies the number of extra sources (one, two or three), meal route (direct or filtered), lower bound on the insulin drive (zero or estimated resting level) and whether to include a square. These \(3\times2\times2\times2=24\) settings involved 800 glucose, 3,472 insulin and 328 disposal regressions, including repeated trials across settings. One of the two lower-bound choices advanced per combination of the other settings.

For the winning setting the seven possible extra insulin sources were \(E,EGP,G_p,G_t,M,A,u_I\). The program tried \(\binom72\) pairs, squared either member and tried four time constants. Of these **168 trials, 48 included administered insulin**. On replay the best such trial ranked 17th by the preliminary loss. The winner used \(G_p,M,M^2\). This was a comparison of estimated drives, well before fitting the coupled ODEs.

| Equation in the winner | Required term or structure | Extra terms selected |
|---|---|---|
| \(\dot G_p\) | \(M\), relaxation of \(G_p\) | \(G_t,A\) |
| \(\dot I\) | Relaxation of \(I\) | \(G_p,M,M^2\) |
| \(U\) | \(U_{ii}\), contribution from \(A\) | \(EGP,M\) |

The expression parser then reads the variables in each right-hand side to create the graph. The subsequent fit adjusts coefficients and time constants jointly. For example, the fitted insulin equation was approximately

\[
24.43\dot I=\max\{25.59,-6.69+1.87(G_p-172.59)+106.35M+542.54M^2\}-I.
\]

Only candidates 07 and 08 used \(u_I\) at all, both via \(\dot G_p\). Both failed numerical agreement between integration grids. The four qualifying models lacked any route from \(u_I\). The [intervention diagnostic](../scripts/audit_automatic_construction.py#L131) automatically found a matched training pair and its largest observed insulin difference at minute 44. In this experiment it ran **after** selection. It could neither reject a winner nor generate an edit.

## 2. CSTR-easy — introducing a different coordinate for the same state

The [easy prompt](../artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_easy_reset_v1/proposer_prompt.txt) gives a single target \(T\), inputs \(C_f,T_f,T_{jf}\), and measured concentration \(C\) and jacket temperature \(T_j\). The reviewed CSTR profiles give no required graph edges. [The scalar generator](../src/autoformalism/research/discovery_scalar.py#L260) uses channel names, units and training observations. Both CSTR tasks use the two searches below.

**Search A.** The [term generator](../src/autoformalism/research/public_signal_equations.py#L60) offers a constant, individual channel levels and differences between channels of like units. A second pass also permits interval changes of any supplied channel. Each pass considers sets of one to four terms. Least squares predicts the observed temperature change on every training interval, using trapezoidal integrals of the rate terms. Identical linear spans are grouped and rank-deficient sets excluded. Each pass shortlists 24 sets. Only second-pass candidates actually using a change enter the additional pool.

| Task | Terms available, ordinary / extended | Sets tried | Distinct full-rank linear spaces | Candidates kept, ordinary / with change |
|---|---:|---:|---:|---:|
| CSTR-easy | 14 / 19 | 1,470 / 5,035 | 410 / 2,605 | 24 / 20 |
| CSTR-hard | 8 / 11 | 162 / 561 | 58 / 304 | 24 / 15 |

The easy winner used the differences \(C-C_f,T-T_f,T-T_j\) and the increment \(\Delta C\). Whenever an increment \(g\Delta x\) wins a place, the code rewrites the model with an integrated coordinate \(Z=T-gx\). For this fit it created `pz`, with

\[
\begin{aligned}
\dot Z &=80.196(C_f-C)+1.0024(T_f-T)+2.5062(T_j-T),\\
T&=Z-80.046C,\qquad Z(0)=T(0)+80.046C(0).
\end{aligned}
\]

There is still only one independent differential state. The change of coordinate is a programmed mathematical operation. The choice of \(C\) and the three differences came from training. The fit did not establish that the factors 80.196 and 80.046 represent a single physical coefficient.

## 3. CSTR-hard — choosing drivers for two additional states

The [hard prompt](../artifacts/phase-c-development-final-v2/public/phase_c_cstr_controlled_reactor_mechanism_canonical_named_hard_reset_v1/proposer_prompt.txt) removes \(C,T_j\). The increment of \(C\) is no longer an option. Search A still runs.

**Search B.** In parallel the [memory search](../src/autoformalism/research/discovery_scalar.py#L123) tries zero, one or two new states. For each state it picks one supplied signal \(x_i\) and writes

\[
\dot z_j=g_j(x_i-\bar x_i)-\lambda_jz_j,\qquad
\dot T=b-\lambda(T-\bar T)+\sum_i a_i(x_i-\bar x_i)+\sum_jz_j .
\]

Bars denote means of initial observations. The rates are positive and the hidden initial values are shared across trajectories. The formula, two-state cap, one driver per state and additive coupling were design choices. With three signals the program enumerates one empty choice, three single drivers and six unordered driver pairs, allowing repetition. With five signals on easy it has 21 choices.

At five trial rates per equation the remaining coefficients can be estimated by linear least squares on training forecasts. The search keeps the best rates per driver assignment and then tries adding one product of two centered supplied signals, including squares. Only the best product reducing squared error by more than 5% advances for that assignment. All rates become continuous parameters during full fitting.

On easy this gives 21 base models and eight product extensions, for \(24+20+21+8=73\) candidates with Search A. On hard it gives ten base models and ten extensions, for \(24+15+10+10=59\). The program takes a turn from each available family before repeating, favoring fewer parameters within a 1% near tie in preliminary error.

The hard winner created `pz0` driven by \(C_f\) and `pz1` driven by \(T_{jf}\). Adding the squared jacket-feed deviation reduced its preliminary normalized error from 0.01646 to 0.00816. With \(c=C_f-1,\ f=T_f-350,\ j=T_{jf}-330,\ y=T-365.444\), the fitted equations were

\[
\begin{aligned}
\dot z_1&=581.41c-5.8294z_1,&z_1(0)&=0.281,\\
\dot z_2&=6.6005j-3.4018z_2,&z_2(0)&=0.454,\\
\dot y&=-0.5577-1.6846y-20.893c+1.4048f-0.1847j+z_1+z_2-0.02284j^2 .
\end{aligned}
\]

The [CSTR acceptance check](../src/autoformalism/research/discovery_checks.py#L105) looks in upstream channel descriptions for feed temperature, jacket and concentration. The richer thermal direction rule loaded on easy is absent on hard and was never applied by this scalar check. Presence of all three roles leaves the physical decomposition of heat unresolved. All twelve hard models violated the separate strict pointwise diagnostic.

## 4. Coupled basins — one prescribed graph, many discharge laws

The [basin prompt](../artifacts/phase-c-development-final-v2/public/phase_c_detention_coupled_noise0_v1/proposer_prompt.txt) specifies downstream depth, two runoff inputs, areas, crests, initial upstream depth, warning depth, two accumulating stores, a directed transfer and an outlet. Here the launcher bypasses the reviewed profiles. The [constructor](../src/autoformalism/research/discovery_transfers.py#L31) recognizes a small set of phrases and channel naming patterns. It combines the stem of `h_down` with the suffix of `initial_up` to create `h_up`. Warning depth does not enter the dynamics.

The code always writes the same balances, initialized by the measured upstream depth and first downstream observation.

\[
A_u\dot h_u=q_u-Q_u,\qquad
A_d\dot h_d=q_d+Q_u-Q_d,\qquad
Q_i=k_i[\max(h_i-c_i,0)]^{p_i}.
\]

The public task motivates the balances and thresholds. The positive power law, dependence on local depth alone and exponent range \([1,2]\) were supplied in code. Cumulative upstream inflow and unused storage at the start guarantee zero transfer on 64 of 360 training intervals. Those intervals allow the algorithm to estimate the outlet from downstream volume changes. For each possible outlet it reconstructs transfer by the downstream balance, then upstream depth by accumulating net inflow.

Each flow has five fixed exponent options (1, 1.25, 1.5, 1.75, 2) and one continuous option. The algorithm ranks 36 combinations by duration-weighted balance errors. The chosen pair allowed both powers to vary and gave \(k_u=72.37,\ p_u=1.4955,\ k_d=54.45,\ p_d=1.4975\). Even the [verification code](../src/autoformalism/research/trajectory_basin_balance.py#L47) checks a particular benchmark identifier and depth names. This is the most task-specific of the four runs.

## What the common selection step established

All 48 shortlisted systems reached fitting. Each received two starts sharing at most 1,000 residual evaluations, with preliminary screens outside this allowance. The [forecast checks](../src/autoformalism/research/discovery_checks.py#L301) covered numerical agreement, sampled domains, implemented mechanism constraints and training NMSE at most 0.10. The stricter pointwise check was recorded separately. Among eligible candidates the program minimized training NMSE, with ties resolved by parameter count and identifier. It locked the four choices before validation. See the [original methods and reproduction commands](PHASE_C_AUTOMATIC_CONSTRUCTION.md) and [all four fitted models](../output/automatic-construction-20261212/training_choices.json).

The forecast comparison tests how well these supplied families and numerical choices worked on familiar tasks. It leaves open whether a program can interpret a new task independently, identify a missing mechanism, and revise its own family when the right alternative never reached fitting.
