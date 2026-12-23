# Formal tasks for the training rehearsal

**Reproduction note added after the first fits.** The original commands
at the end of this document preserve the spelling experiment. For the
[reported run](PHASE_C_FORMAL_TASK_RESULTS.md) use the [replay
instructions](PHASE_C_FORMAL_REPLAY.md#all-28-presentations) instead.
They keep these scientific requirements and assign numerical symbols by
[declaration order](PHASE_C_FORMAL_COORDINATES.md) before fitting.

Decisions fixed before the run on 22 December 2026 (HST). The main condition
assumes a scientist supplies a structured task. The
[reviewed catalog](../configs/phase_c_formal_tasks_v1.json) is our reading of
the public documents for this experiment. It has not had external scientific
review. Generalization of the prose interpreter is a separate question.

## What is fixed

Each of 18 documents has a digest, citations to numbered lines and one
interpretation. Two pairs have identical formal readings. Multiple releases
of the same document always receive identical requirements. Citations,
review notes and document names do not enter the scientific rules. The
digest distinguishes independent runs of synonymous documents and is
discarded before the constructor sees the task. The task language accepts
no optimizer, equation, coefficient, seed, named benchmark, training example
or score. Use the same schema with new symbols and roles for another task.

* Forecast every target after time zero. Make only the observed start, inputs,
  optional auxiliary histories and declared fixed quantities available.
  Treat external signals as continuous linear interpolants of the supplied
  knots. Use the supplied rates directly. No time jumps, prefix fits, fitted
  event-specific parameters, unknown prehistories or later target resets.
  Exposure to an auxiliary trajectory assumes it will be available over the
  entire prediction horizon.
* For common hidden preparation, internal starting quantities must be shared.
  The initial target reading sets the observed output. A transformed state
  coordinate may depend on that reading if the transformation preserves the
  shared physical preparation. Under shared causal initialization a hidden
  start can use known quantities at time zero through a common rule. Measured
  storage levels start at their respective supplied readings.
* Require each commanded external input to reach at least one target unless
  explicitly excluded. A measured proxy alone does not count as using the
  command. Indirect paths through generated quantities count. A required
  source does not prescribe a direct edge or an effect size.
* An explicit delay requires a distinct dynamical intermediate. Memory by
  itself can include the target. The path constructor tries a distinct
  intermediate for memory. That restriction is a search hypothesis. The
  public check remains weaker. The same distinction applies to the additive
  baseline used to realize a regulated loss.
* Preserve the stated units. Do not transfer named labels, signs or units to
  anonymous channels. Apply explicit signs and the recorded semantic reading
  of absolute temperature, concentration, removal and nonnegative storage.
  The direction of regulation is not specified by the word "regulates".
  No probability of scientific correctness or observation noise is imputed.
  Exact equalities are conditional diagnostics, including on noisy variants.

## Consequential readings

| Public statement | Interpretation in the main condition | What remains open |
|---|---|---|
| A causal contribution of input timing and amount | Require the path. A delay is required only where stated. | Functional form, dimension and response magnitude. |
| Delayed action on removal | Require the regulator to reach the measured removal rate through memory or act through a hidden loss on the stored target if the rate is unobserved. | The supplied baseline is optional under the text. The search tries it as an additive contribution. The second command has no assigned endpoint. |
| Anonymous regulator and source-like auxiliary | Leave the regulatory target sign open in both observation settings. Follow the auxiliary heading for the source-like channel. | No implicit mapping to a named task. |
| Balance with transport, internal generation and exchange | Respect explicit physical role bindings when given. With anonymous drivers leave port assignment to the graph search. | A path alone cannot verify attribution or identify a heat law. An auxiliary alone is insufficient under the strict external-input reading. |
| Input-driven memory or persistent coupling with nonlinear feedback | Distinguish a memory requirement from the stronger request for sustained coupling and nonlinear feedback. | Feedback and internal state identity need evidence beyond path checks. |
| Threshold storage | For connected stores require one equal-volume transfer and the indicated starts. For disconnected stores exclude the other site's input, initial level and geometry. | Outlet law and coefficients. Surveyed warning levels are context. |

The executable input and adapters are [formal_task.py](../src/autoformalism/research/formal_task.py)
and [formal_contract.py](../src/autoformalism/research/formal_contract.py).
These are bounded mathematical interfaces. Some have dedicated solvers,
including the conserved-transfer module. Availability of those solvers and
task knowledge encoded in roles must be disclosed. Unsupported input must
fail closed. Never dispatch by benchmark ID, word matching, model error or
directory name. In particular the path from administered insulin to the
insulin target is **not supplied**. Tests change the channel names and
exercise separately declared and unassigned mathematical roles.

## Run and verification

Run the [combined policy](PHASE_C_JOINT_RESPONSE_PLAN.md) once on every
presentation from fresh training packets. Use the original candidate budgets
and protective checks. Do not add the optional [extra feature pass](PHASE_C_FEATURE_REVISION_RESULTS.md),
solicit new model suggestions, import previous fits or compare policies to
choose a per-task winner. Forecast all schedules even where the scientific
assessment remains unresolved. Record unchanged or unsupported outputs.
Compare initial and final forecasts and the preceding all-training rehearsal
descriptively, after selections have been committed. Use the prior practical
margin of the larger of 0.0001 and 5% of the smaller NMSE. Report trajectory
features, intervention responses, graph limitations, work, individual losses,
repeat presentations and agreement under equivalent inputs. Replay exported
models independently without post-start observations.

The raw input directory has one folder per presentation containing only
the original `proposer_prompt.txt` and `train.json`. It is separate from the
results. Use the project environment and run from the repository root.

```bash
export PYTHONPATH=src:. PYTHONHASHSEED=0 OMP_NUM_THREADS=1
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
python -m scripts.formal_tasks.prepare --public "$PUBLIC" --root "$OUTPUT"
python -m scripts.protected_rehearsal.connected --public "$OUTPUT/compiled" \
  --root "$OUTPUT/run" --workers 6
```

Repeat both commands unchanged to resume. Public digest, channel roles,
training identity, reader, environment, work and final choices are sealed.
The derived text carrier inside `compiled` holds only a version line,
the source digest and canonical task JSON. Original public documents and
benchmark data remain untouched. The formal inputs cannot select a release,
a numerical solution or a validation or test trajectory.
