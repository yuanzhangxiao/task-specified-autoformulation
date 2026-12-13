# From public instructions to equation search

[Experiment report](../output/public-interpretation-20b-20261212/REPORT.html) · [Fitted training models](../output/public-interpretation-20b-20261212/training_models.json) · [Previous experiment](PHASE_C_INPUT_ROUTES.md)

## What the earlier 17 abstentions meant

Interpretation turns the words in a task into obligations for construction. It binds the drivers and endpoints of each required pathway, whether memory is mandatory, which external inputs must be used, and how hidden initial conditions can be obtained. The earlier interpreter matched controlled phrases and checked them against channel roles. The 17 cases stopped before a single equation was fitted.

| Variants | First failed check | Further difficulty |
|---|---|---|
| 12 anonymous and one harder device | Channel descriptions omitted units and did not match the narrow unit-optional pattern | Some use generic role names. Others require nonlinear feedback or distinguish transport, exchange and internal generation without identifying all drivers. |
| Two named hard T2 | A named removal rate was absent from the observed target list | A required quantity can be generated inside the model. |
| Two independent storage controls | The prose and fixed covariates did not match a linked two-store balance | One supplied input is explicitly disconnected. Forcing the system to use it would violate the task. |

These are development variants. Shared schedules, parameter perturbations, noise levels and changes in wording do not constitute independent benchmark families.

## Results on December 12

The combined procedure increased coverage from **11 to 16 of 28 variants**. The five additions were anonymized versions of tasks already represented by other prompts. All 248 earlier candidate results and the validation curves and scores of all 11 original winners reproduced exactly. The unchanged winners have priority by design. The run used no test trajectories.

| Group | Exact interpretation by distinct prompt | Exact by variant | Variants fitted | Passing candidates | Verified forecasts |
|---|---:|---:|---:|---:|---:|
| Earlier abstentions | 6/11 | 8/17 | 5 | 66/104 | 5/17 |
| Earlier winners | 3/7 | 5/11 | 11 | 125/248 | 11/11 |

**What did 20B add?** A retrospective control considered all 17 abstentions using the extended rules without reading any 20B replies or scores. For a single external input, measured target and mechanism, it tried ordinary and delayed paths under each of two initialization policies. It retained a proposal only when a single possibility passed. It reproduced exactly the same five contracts and all 104 shortlisted fit inputs. No second fit was needed to establish input identity. This control was designed after seeing the results. It shows that deterministic enumeration sufficed here. An advantage for 20B on ambiguous tasks remains unestablished.

| Newly supported variant | Qualified / attempted | Train NMSE | Validation NMSE |
|---|---:|---:|---:|
| Anonymous T1 easy | 20/24 | 0.001731 | 0.001317 |
| Anonymous T1 hard | 13/24 | 0.001752 | 0.001281 |
| Anonymous perturbed T1 easy | 17/24 | 0.004877 | 0.004768 |
| Anonymous perturbed T1 hard | 14/24 | 0.004525 | 0.003010 |
| Opaque device easy | 2/8 | 0.072034 | 0.070184 |

The anonymous T1 instructions permit either sign. The named T1 protocol also tests a positive local effect, so the qualification counts are not directly comparable. On the previously supported T2-easy prompts, 20B labeled administered insulin forbidden. Preserving the deterministic input requirement prevented this answer from removing an intervention.

### Twelve remaining abstentions

- **Three exact interpretations exceeded the available constructor.** Both hard device variants require persistent coupling and nonlinear feedback. One anonymous balance requires resolving the individual drivers of transport, internal generation and exchange. The classification question only asked for the balance category.
- **Nine differed from the review labels.** Four anonymous T2 variants had unresolved input use and removal roles. Two named T2-hard variants replaced an unobserved removal process with a generic delayed influence on glucose. One anonymous balance missed the shared preparation. Both disconnected basin variants used the correct local inlet, area and threshold but labeled the mechanism a generic path with the wrong initialization policy.

### Nonlinear additions

ACES job 2528703 returned 18 structured interpretations and seven usable nominations in eight attempts. The CSTR-hard nomination reached its token limit. Every valid nomination chose a hyperbolic tangent. Two failed the event or target error limit, three had unresolved local direction, and two lost the response to the single insulin intervention. Four of the seven would have lowered aggregate validation NMSE. These scores were computed after the decisions were locked.

For perturbed T2-easy, adding a term proportional to the hyperbolic tangent of standardized plasma glucose in the **glucose equation** reduced validation NMSE from 0.01951 to 0.01371. Its training error on the insulin difference between train_015 and train_003 rose from **0.453 to 5.783 pmol/L RMSE**. The observed difference had RMS 3.486 pmol/L, giving a 1.743 pmol/L limit. At minute 44, the reference difference was 15.19 pmol/L. The original predicted 15.41 and the proposed revision predicted 12.19. The supplied EGP and tissue glucose trajectories also differed. This comparison tests response reproduction and cannot identify the causal effect of infusion alone.

Correction on December 13. The perturbed case edited the glucose equation. The canonical case edited the insulin equation. Both used the same driver. The [event-level replay](PHASE_C_ROLE_CONSTRAINTS.md) includes unchanged refits and tests the limits that the original run skipped after an earlier failure.

Across the exhaustive comparison, 11 of 84 edits passed the training safeguards. The best eligible relative gain over the simpler alternative was about 0.50% on T1-easy. No edit met the 5% threshold. The full search tested three transformations on existing drivers. It leaves open whether a new driver, an interaction or a different family would help.

## Protocol

1. Read the public text and channel names from the training partition. Number the mechanism clauses. Give GPT-OSS-20B one schema-constrained interpretation request per distinct packet. The 28 variants contain 18 distinct packets. The model never sees a model identifier, a reviewed mapping, a test measurement or a validation score. A cached receipt links a reply to the request by content hash. Raw replies are untrusted. Duplicate fields, undeclared channels, invalid choices, conflicting roles and unresolved conditions cannot supply a new model.
2. Test the output on every task. The existing deterministic interpreter keeps priority wherever it succeeds. For those tasks, the 20B response is evaluated independently and cannot change the choice. Reconstruct and fit all 248 previous candidates afresh and require exact reproduction of the candidates, outcomes and rankings. Elsewhere, compile the proposed obligations, or report why the algorithm still abstains. A reply can correctly identify an obligation outside the executable library.
3. Search each new executable contract with the same training budget as before. Allow up to 24 shortlisted parents and two starts sharing 1,000 residual evaluations per parent. Apply the existing simulation, effective pathway, intervention and domain checks. Keep the original family of three intervention edits and the option to generate an observed intermediate. The training admission limit is mean NMSE 0.1. A verified forecast means a training-selected model passes the independent checks and a numerical validation replay. There is no cutoff on validation error.
4. Freeze all decisions before reading validation. Compare the raw responses against the archived public role bindings and additional operational labels. Score a response as an exact match only if every requested field agrees. Those labels include assumptions, such as interpreting a supplied baseline-like removal as the baseline. A field disagreement need not be a scientific mistake. Separately check the effective fitted equations of the winner. Do not use those checks to choose a runner-up.

### New support in the constructor

All tasks use the same role-based rules. The interpreter and constructor contain no new release-ID switches. The following extensions were designed after seeing the earlier failures. Accordingly, the experiment measures the combination of 20B and an expanded interface. It cannot attribute the coverage gain to the LLM alone.

- **Unspecified units and signs.** Unitless channels can enter an equation in their own scales. A missing unit cannot justify subtracting two quantities. Unsigned paths require an active contribution. Delayed paths also require an explicit differential intermediate and a resolved local gain through that state.
- **Unobserved loss.** When a delayed regulator, a stock and a supplied baseline are bound, try a filtered regulator and an algebraic loss. In abbreviated form, let \(s\) be the mean regulator level on training observations, \(r\) the regulator and \(b\) the supplied baseline. Try
  \[
  \dot m=(r/s-m)/\tau,\quad m(0)=r(0)/s,\quad L=b+|a|m,\quad
  \dot y=F-\gamma L.
  \]
  The fitted conversion \(\gamma\) must be positive. The loss is inferred under the assumption of a nonnegative regulator. A named removal channel stays distinct from the stock and from the baseline. When the total is measured, the existing instantaneous additive readout is used instead.
- **Isolated storage.** For an explicit disconnection, generate only the observed store with its local inflow, area, threshold and measured initial level. Reuse the same five fixed powers and one adjustable power for nonnegative excess over a threshold. Verify the volume equation symbolically and check the simulated storage on two grids. A nonlocal source violates isolation.
- **Abstention.** The interface distinguishes coupled nonlinear feedback from a simple memory. It also distinguishes a three-part balance from an ordinary scalar regression. It cannot yet certify general nonlinear feedback or bind anonymous transport roles uniquely. No weaker obligation is substituted.

### Expansion, tested separately

For each eligible previous winner, the runtime finds the observed differential equation with the highest normalized training error. It gives 20B the equation and mean discrepancies of observed and predicted rates in five bands of each existing driver. The response chooses a driver and one of \(\sin z\), \(\tanh z\), \(\exp(-z^2)\), or abstention. Here \(z\) is standardized with the training mean and standard deviation. The coefficient of the added term starts at zero. Closed balances and models with no differential target stay unchanged. This is a bounded extension of the earlier vocabulary, not free-form equation generation.

Both the unchanged equation and the expanded equation start from the incumbent estimates and receive the same fit budget. Reapply all training checks. As a design choice, protect every event and target using an NMSE ceiling of \(\max(1.1E_{old},10^{-4})\). Allow an extended equation only if its training NMSE is more than 5% lower than the better eligible simple model. The 5% threshold charges for complexity. It is not a significance test.

The same frozen requests define an additional, more expensive search over all 84 possible single-term edits. It shares the identical refits. Each 20B nomination is evaluated by looking up its own precomputed fit. The full search never changes which term the 20B arm evaluates. The report also shows the lowest training-error term without safeguards and the best admissible term without the 5% requirement. These are diagnostic controls only.

## Reproduction

The experiment uses the archived training cohort from the preceding input-route run to define the regression and expansion tests. The generation batch can be prepared once, then submitted and retrieved on ACES. Local CPU work can proceed while the GPU is queued.

```bash
export PYTHONPATH=src:. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
root=output/public-interpretation-20b-20261212
.venv/bin/python -m scripts.public_interpretation prepare --root "$root"
.venv/bin/python -m scripts.prompt_20b_transport submit --root "$root"
.venv/bin/python -m scripts.public_interpretation controls --root "$root"
.venv/bin/python -m scripts.public_expansion --root "$root"
.venv/bin/python -m scripts.prompt_20b_transport status --root "$root"
# After completion
.venv/bin/python -m scripts.prompt_20b_transport fetch --root "$root"
.venv/bin/python -m scripts.public_interpretation freeze --root "$root"
.venv/bin/python -m scripts.public_interpretation verify --root "$root"
.venv/bin/python -m scripts.score_public_interpretation --root "$root"
.venv/bin/python -m scripts.check_single_path_control --root "$root"
.venv/bin/python -m scripts.report_public_interpretation --root "$root"
```

The generation manifest pins the model revision, workers and request digests. An existing submission intent cannot submit twice. Completed fits use immutable checkpoints. Changing the source identity or inputs requires a fresh result directory. Only the training and development validation partitions enter this experiment.
