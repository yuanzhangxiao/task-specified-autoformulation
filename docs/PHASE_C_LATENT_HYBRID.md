# A language model can nominate a hidden quantity in the graph search

Development experiment, 24 December 2026. The formal freeze, scoring
protocol, public tasks and manuscript are unchanged.

## Findings on T2

**Keep the deterministic constructor and give the language model a way to
propose additional, testable hypotheses.** Both could propose a hidden
response between the same two quantities. A model name has no effect on
the likelihood. The useful intervention is to change which links receive
a limited fitting budget. The results here leave the interpretation open.

The study used all eight T2 presentations. They pair four numerical panels
with two ways of naming the channels. Each presentation has 16 training and
four validation events. The eight are related, and identical prompt texts
were queried only once per model, decoder and seed. The previous validation
scores were already known to the investigators. This is development evidence.

### Adding one state to a frozen recommendation

| Graph search | Extra fits | Optimizer evaluations | Training NMSE | Validation NMSE | New state kept | LLM also proposed the selected extra state |
|---|---:|---:|---:|---:|---:|---:|
| Frozen reference | 0 | 0 | 0.007668 | 0.006819 | — | — |
| Deterministic extension | 24 | 178 | 0.007560 | 0.006753 | 6/8 | — |
| GPT-OSS-20B hybrid | 24 | 188 | 0.007587 | 0.006753 | 6/8 | 4/8 |
| Qwen3.8-27B hybrid | 24 | 178 | 0.007562 | 0.006753 | 6/8 | 3/8 |

Each extension had the same fitting limits. Costs count reused fits in
each arm. Two hard cases retained the parent under all three policies.
The score reduction versus the original freeze is about 1%. It is shared
by the deterministic control. None of the 20 output comparisons worsened
beyond the prespecified practical band relative to the freeze. Two improved.
One of the eight presentations improved beyond the band. The remaining
seven were within it. The tolerance is the larger of 0.0001 and 5% of the
smaller NMSE. It describes practical closeness and has no coverage guarantee.

A control let only LLM nominations compete with the same frozen parent.
GPT-OSS used 13 additional fits and Qwen used 18. Each retained an
addition on four presentations. Both averaged 0.006834 on validation.
They were within the band on all eight presentations against the original
reference, and worse on one against the deterministic extension. In the
hybrids, ten of 24 fits in each arm were nominated by the LLM. Keeping
deterministic alternatives available helped when the LLM omitted a useful
route.

The tie between the three extensions is exact, down to all 32 validation
trajectories compared at full stored precision. GPT-OSS selected a different
addition on two presentations and Qwen on one. These were the anonymous
easy cases. On the canonical panel the control used `v06 → z → v03`
and GPT-OSS used `u02 → z → v01`. On the perturbed panel the three
choices connected `u02` to three different outputs. Both `v06` and `u02`
were zero throughout all corresponding validation events. Their new
centered states therefore stayed at zero. Their drivers did vary during
training. The hybrid forecasts differed from the control on four training
events for GPT-OSS and one for Qwen. The comparison needs new input
variation to separate those hypotheses.

### Giving the LLM a choice before the first fit

This separate comparison gives each search the same unfitted graph core
plus one alternative. Each of the 24 policy decisions (20 unique fitting
runs) initially declined scientific endorsement. Numerical recovery followed
by the common equation revision yielded complete forecasts. The common
branch leaves out the parallel search and gain calibration available to
the complete freeze. The table gives the resulting validation NMSE.

| Graph choice before fitting | New route active after revision | T2-easy mean | T2-hard mean |
|---|---:|---:|---:|
| Original two slots | — | 0.007933 | 0.174319 |
| Deterministic nomination | 4/8 | 0.006784 | 0.156540 |
| GPT-OSS-20B priority | 2/8 | 0.007777 | 0.156681 |
| Qwen3.8-27B priority | 5/8 | 0.006462 | 0.156540 |
| Complete freeze for context | — | 0.007933 | 0.005705 |

Both language models supplied a usable alternative in every presentation.
Each changed the optional slot relative to the deterministic policy in
six of eight presentations. Among those six, the added route was active
after revision in four for Qwen and two for GPT-OSS. Qwen's fifth active
route was also the deterministic choice. These are counts of graph edits,
and two ways of naming the same set of trajectories are related trials.

In all four easy presentations Qwen put the delayed effect of the first
target on the disposal output into the second slot. The control had
prioritized disposal feeding back to itself. All four Qwen graphs had
lower mean validation NMSE than the frozen reference. Against the matched
control one was better, two were within the practical band and one was
worse. The per-output tradeoff matters even when the mean is favorable.
The reduced branch performed poorly on hard across methods. The original
two slots did too. This motivates retaining the parallel search.

### Would the full pipeline accept the alternative?

This [retrospective check](PHASE_C_LATENT_PORTFOLIO_CHECK.md) was added
after seeing validation for individual candidates. It compares each revised
initial graph with the complete frozen incumbent using the training records
alone. Neither the fitting procedure nor the primary recommendation changes.

* Applying the existing event, shape and intervention protections admitted
  **zero** replacements across the four early-graph policies. The total
  NMSE for every policy stays at 0.006819.
* Checking graph and numerical prerequisites and then comparing average
  training NMSE alone would switch three presentations for the deterministic
  alternative, two for GPT-OSS and four for Qwen. Mean validation NMSE
  would be 0.006245, 0.006741 and 0.006084 respectively. For Qwen, eight
  individual outputs improve versus the complete freeze, eight remain near
  and four worsen beyond the practical band. This diagnostic did not
  determine which model to deploy.

One example shows why. In canonical named T2-easy, validation NMSE was
0.009352 for the freeze, 0.006175 for the early deterministic challenger
and 0.006958 for the Qwen challenger. All three Qwen output scores improved
relative to the freeze on validation. Yet on training events `train_011`
and `train_012`, the Qwen disposal error went from 0.000227 to 0.002388
and from 0.000257 to 0.001744, respectively. It also lost individual
trajectory features. Showing the alternative with these qualifications
is different from making it the primary forecast.

## What is being tested?

A scientific statement about a hidden quantity has two parts. One part says
what that quantity might represent. The other predicts a measurable consequence.
A name can suggest an interpretation without identifying the physical quantity.

In this experiment a proposal is a six-field record. Only three fields enter
the numerical search, a public driver $d$, a public recipient $y$ and a sign
$s \in \{-1,+1\}$. The remaining fields are a name, whether the proposer thinks
a pathway is required, and a prediction in words. The public contract alone
determines requirements. In particular an LLM cannot forbid the alternatives.
We never execute generated expressions. Claims in prose are unverified.

### Candidate construction

1. Ask the LLM for up to four state proposals from the public prose and allowed
   endpoints. It sees no training or evaluation outcomes, fitted graphs or
   simulator equations. The allowed roles come from a reviewed reading of the
   same document. This experiment assumes that reading is available.
2. Check the schema, unique fields, exactly spelled endpoints, length and
   direction. Collapse equivalent signed triples. Keep who proposed them and
   distinguish a proposal for an existing state from a new graph edit.
3. Construct the mandatory graph independently. Generate a numerical pool
   over declared endpoints. Compile each eligible addition as a single new
   state with a positive time constant,

   $$
   \tau\dot z=d-z,\qquad
   F_y^{\mathrm{new}}=F_y+s|g|(z-c)/r.
   $$

   Here $F_y$ is the equation's right side at the chosen insertion point.
   It can represent a derivative or an algebraic value. The solver accounts
   for coordinate and time conversions. The stable filter, additive input,
   centering $c$, scaling $r>0$ and initialization convention come from the
   constructor. $d$ is simulated if it is a model output. In a forecast the
   latent filter never reads a future observed output.
4. Screen the required paths, exclusions, training clauses and usable signal
   variation. Treat these as necessary conditions. Rank on training data.
   Deduplicate a driver and recipient within the fit budget. The initial
   graph experiment uses a residual projection on observable proxies. The
   frozen-parent experiment differentiates the coupled rollout and ranks
   prospective reductions in squared error. A local screen is a heuristic.
5. Fit and review with the same numerical budget within each comparison.
   Admit a new graph only under the applicable safeguards. Recheck the
   effective signed path at the training observations. Separate numerically
   useful forecasts, stable fits and support for the asserted scientific claim.

For example, a smoothed insulin state influencing disposal does not uniquely
identify a remote biological compartment. Under the invertible change
$z=a m+b$, the same equations can use a centered, dimensionless internal
state $m$. A component satisfying $\dot m=\alpha I-\beta m+\gamma$ with
$\beta>0$ gives $z=(\beta m-\gamma)/\alpha$ and
$\dot z=\beta(I-z)$ for $\alpha\ne 0$ in the same clock. The report verifies
the affine derivatives, clock and initial conditions of each reported
rescaling rather than inferring them from state names.

### Search rule

Let $R$ be the required paths from the public contract and $\mathcal{D}$
the training events. With a fixed graph $G$ and a set $\mathcal{P}$ of
checked signed triples, the language model influences priority only.
For the extension comparison the rule can be written as follows.

```text
Given the training model G and the public roles R
  Collect signed route proposals P without using any numerical outcomes
  For each permitted driver and recipient
    If a one-state route already exists, record its signs and skip the pair
    Otherwise screen a new stable response against R and the training clauses
    For each supported sign, estimate the loss reduction at candidate timescales
  Order the surviving proposals by predicted reduction on training events
  Reserve at most two distinct pairs for the best suggestions in P
  Fill a total of up to four pairs from the remaining ranking
  Fit each added state separately, holding the parent fixed
  Remove candidates that violate the graph or training protections
  If none survives, return G
  Otherwise prefer a nominated survivor within the simplicity margin of the best
  Keep all semantic interpretations of the chosen route as unverified hypotheses
```

For a frozen rollout, let $r$ be the vector of scaled training residuals
(observed minus simulated) and let $h_\tau$ be the derivative of the
predictions with respect to a new gain at zero. With sign $s$, fitting a
nonnegative magnitude to the linearized response gives the ranking score

$$
 \max_\tau \frac{[s\,h_\tau^\top r]_+^2}{h_\tau^\top h_\tau}.
$$

A zero-sensitivity direction is skipped. This score accounts for feedback
through other equations and is local to the original trajectory. The exact
nonlinear rollout can contradict it. In particular, passing this screen
does not guarantee any improvement in validation. The first-construction
supplement instead uses observable proxies because the parent has no
fitted trajectory at that point.

### Comparisons

* [Primary plan](PHASE_C_LATENT_HYBRID_PLAN.md). Extend each existing
  recommendation or keep it. Compare additional search at the same budget.
* [Early construction](PHASE_C_LATENT_CONSTRUCTION_CHECK.md). Introduce the
  alternative at graph construction, before the first fit.
* [Numerical replay](PHASE_C_LATENT_REPLAY_CHECK.md). Recover forecasts from
  the first-stage optimizer logs. A scientific refusal stays on record.
* [Further revision](PHASE_C_LATENT_REVISION_CHECK.md). Use the same protected
  refits and equation revisions after the initial graph choices.

All further analyses are exploratory. No held-out scores change a choice.

### What does the language model add?

It can give an operational quantity a scientific interpretation. For example,
on named T2-easy, guided Qwen seed 100 called one state *Remote insulin
action on disposal* and predicted a delayed increase in disposal above
the supplied insulin-independent contribution after a sustained increase
in plasma insulin, with glucose held fixed. The public prompt asks for
delayed insulin action. Credit for that requirement belongs to the prompt.
The nomination explains a possible role and predicts a direction.

The archived primary T2-easy solution already realizes that suggestion.
In the original clock, rescale the internal coordinate $m$ to
$z=25.58715134+111.50725732m$. To the precision shown,

$$
\dot z=\frac{I-z}{11.018897},\qquad z(0)=I(0),\qquad
U=U_{\rm rest}+0.02051403\,(z-25.58715134).
$$

$U_{\rm rest}$ includes all other terms in the fitted disposal equation.
The same state also affects the insulin equation. Holding the other arguments
of the disposal equation fixed, an imposed driver increase $\Delta I$
adds $0.02051403\,\Delta I(1-e^{-s/11.018897})$ to this term after $s$
minutes. That is a conditional prediction. An insulin infusion can also
change other arguments in the coupled model.

Across the 13 training events with both fitted peaks strictly inside the
observation window, the maximum of this memory follows the simulated
insulin maximum by 8 to 22 minutes (median 10). A time constant is a
response speed. The peak lag also depends on the driver trajectory.

On the 16 training events, the disposal NMSE is 0.00800 in the frozen model,
0.04942 if the instantaneous simulated driver replaces the filtered signal
and 1.98118 if the memory stays at its initial value. The substitutions
affect every use of the state. No coefficients were changed. These results
show dependence on a delay in this fitted realization. They cannot establish
a unique cellular mechanism or compare the best attainable fits of the
three model classes. Holding a fitted graph and all its equations fixed, two distinct
names for the same state yield exactly the same likelihood for all observed
data. To distinguish the interpretations one would need additional predictions
that differ, or an independent measurement of the proposed quantity.

### An example where language changed the graph

On named T2-easy, Qwen seed 103 nominated a *glucose-mediated disposal
signal*. Unlike the delayed insulin mechanism, this specific route is
optional. It was available to both policies. At initial construction,
the numerical control prioritized a filtered version of $U$ feeding back
to $U$. Qwen's suggestion gave glucose priority for that slot. Both
competed against the same core. Following numerical recovery and subsequent
revision, the Qwen graph retained its positive link on both named T2-easy
presentations. This is a separate control with a shorter search than
the complete frozen pipeline.

In the canonical case take $G_*=172.583340$ in the units of $G_p$ and let
$z_G$ denote the fitted memory in those same units. The surviving calculation
can be written, to the stated precision, as

$$
 \dot z_G=(G_p-z_G)/6.40066,\quad z_G(0)=G_*,\qquad
 U=R-0.0339764(G_p-G_*)+0.0632215(z_G-G_*).
$$

$R$ collects the remaining terms, absorbing a constant shift of origin.
The negative immediate slope was fitted. The proposer supplied only the
positive delayed sign. With all other inputs and coordinates fixed, a unit
step up in $G_p$ changes the readout by

$$
 -0.0339764+0.0632215(1-e^{-s/6.40066}).
$$

This expression changes sign after about 4.93 minutes. Its long-time value
is +0.02925. The report checks both coefficients by differentiation of the
compiled equation and by changing each argument separately at training
starts. The immediate decrease is a reason for scientific review. This
conditional mathematical exercise is separate from the coupled response
to a meal.

A second check used the fitted Qwen graph on all 16 canonical named easy
training events. Its disposal NMSE was 0.003133. Replacing $z_G(t)$ by
simulated $G_p(t)$ gave 0.061088. Holding $z_G$ at its initial value gave
3.71947 and violated a domain constraint. Replacing only $z_G(0)$ by the
observed $G_p(0)$ gave 0.004000. That change alone increased disposal
NMSE on `train_011` from 0.00239 to 0.00942 and on `train_012` from
0.00174 to 0.00859. No parameters were refitted. Delay contributes to
this particular model, and initializing the memory at the observed driver
does not resolve the two losses.

Qwen also suggested saturation at high glucose. The representation here
transmitted the dependency, delay and direction. Saturation was text only.
The exhibited contribution is linear at steady state. This illustrates why
a model should carry the original hypothesis and the narrower, testable
mathematical statement separately. No amount of good forecasting can verify
a scientific claim that was never implemented.

### Prompt-level checks

The 80 recorded replies use four distinct public documents. Each procedure
uses 20 attempts. A route match asks for both driver–recipient pairs and
the reduced removal direction. When a removal rate is observed, this means
the regulator increases the rate. When only the stock is observed, this
means the reduced effect decreases the stock's derivative. More complicated
physical realizations remain possible. “Clean” additionally excludes
contradictory signs for either requested pair and extra claimed obligations.
The strict parser rejects a malformed batch as a whole.

| Proposer | Decoder | Usable | Route match | Clean | Median request time |
|---|---|---:|---:|---:|---:|
| GPT-OSS-20B | Plain | 15 | 11 | 9 | 1.25 s |
| GPT-OSS-20B | Guided | 18 | 12 | 7 | 1.28 s |
| Qwen3.8-27B | Plain | 20 | 12 | 11 | 59.11 s |
| Qwen3.8-27B | Guided | 20 | 12 | 11 | 59.45 s |

Both models received a structured instruction even in the plain condition.
These times include the local inference request and exclude server startup.
In the 20 paired requests per proposer, Qwen returned identical signed link
sets across decoders 20 times and GPT-OSS did so three times, counting
rejected batches as empty. Timing depends on the deployment. Qwen generated
many more tokens, including
internal reasoning tokens. Only final answers enter the assessment.
On the named prompts Qwen guided matched 10/10, GPT-OSS guided 8/10.
Normalizing Unicode spaces in descriptive text alone lifted GPT-OSS to 10/10
on named prompts and 14/20 overall. That diagnostic never changed the trials.

For anonymous text, the guided proposers failed in different places.
GPT-OSS matched 0/5 easy and 4/5 hard. Qwen matched 2/5 easy and 0/5 hard.
On hard, some replies described self-regulation of the regulatory target.
That is a possible model feature. It does not supply the requested removal
path to the stock in the reviewed specification.

The report also evaluates all draws of two guided responses from the saved
pool. For two GPT-OSS answers, one of each and two Qwen answers, the union
covered the requested roles in 75%, 80% and 67.5% of draws, respectively,
with equal weight on each document. If the union also had to avoid opposite
signs, these frequencies became 37.5%, 54% and 67.5%. These are descriptive
subset calculations. A combined provider policy was never selected or fitted.
The [channel-only control](PHASE_C_LATENT_NAMES_CHECK.md) removes the explicit
mechanism request and permits direct links.

### Choosing a proposer

For a single request that should supply an explanation, we would start
with [Qwen3.8-27B](https://huggingface.co/Qwen/Qwen3.8-27B). It produced
a parseable reply more consistently under our instructions, including
when the decoder did not enforce the schema. For inexpensive repetitions
[GPT-OSS-20B](https://openai.com/index/introducing-gpt-oss/) took much
less inference time here. The model sizes also mean different things.
Qwen [reports 27 billion active parameters](https://huggingface.co/Qwen/Qwen3.8-Flash-Next)
for Qwen3.8-27B. GPT-OSS-20B activates about 3.6 billion per token. Deployment, output lengths and request settings
affect the difference. Neither model can substitute for graph checks.
The number of distinct prompts is too small to infer a general ranking.

### Implication for the manuscript

In the problem formulation a latent state is an unobserved dynamical
variable. Its proposed scientific meaning and testable predictions should
be recorded separately. In the method, the LLM and the algorithm may
nominate the same dependency. The algorithm decides which mathematical
realization to test, estimates its parameters and checks its consequences.
The present experiment tests one realization per signed route. It assumes
reviewed public roles, and it does not establish that a name, time scale
or route identifies a particular physical entity. We would present this
as a controlled extension to the frozen method.

## Reproduction

The experiment uses the existing December training release, predictions and
validation packages. The code refers to the compiled public tasks and
frozen run under `output/formal-position-20261222`, the method and training
replay under `output/formal-freeze-20261223`, and the sealed intake under
`output/formal-validation-20261223`. The code below runs in the same
checkout and virtual environment as those releases. It requires their
verified files. Data, weights and provider receipts stay outside Git.
The glob selects the study cohort only. A task's formal roles, observed
values, equations and domains drive all graph and fitting decisions.

```bash
set -euo pipefail
export PYTHONPATH=src:. PYTHONHASHSEED=0
export OPENBLAS_NUM_THREADS=1 MKL_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1
export OMP_NUM_THREADS=1 NUMEXPR_NUM_THREADS=1
inp=output/connected-rehearsal-20261222/inputs
out=output/latent-hybrid-20261224
for model in oss qwen; do
    python -m scripts.latent_hybrid.propose stage "$out/prompts" \
        "$inp"/*_t2_*/proposer_prompt.txt --model "$model"
    (cd "$out/prompts/$model" && shasum -a 256 plan.json worker.py run.sh > SHA256SUMS)
done
```

For a fresh batch, transfer only `plan.json`, `worker.py`, `run.sh` and
`SHA256SUMS` to one new directory per model. From there on ACES, with
the pinned weights, tokenizer assets and the vLLM 0.27.1 image staged at
the paths in `run.sh`, submit once per model using
`sbatch --parsable --time=01:35:00 --output=worker.log run.sh "$PWD"`.
Collect each `calls.jsonl` beside its plan. For a replay use the cached
receipts. The server receives identical messages per seed and document,
once under constrained decoding and once without it. Both use a schema
described in the message, low reasoning effort, temperature 0.7 and at
most 4,096 completion tokens. Equal limits do not equalize GPU cost.

The recorded batches used a single H100 on the same node, one at a time.
Job 2608130 ran GPT-OSS-20B. Qwen job 2608163 reached its original
38-minute wall time. The continuation (`continue_batch.py`) retained the
first 34 responses byte for byte. One interrupted generation had no final
content and the following connection was reset. Job 2608331 ran the six
remaining request keys, including those two. No malformed model answer
was retried. This amounts to 80 completed requests and two interrupted
attempts. GPU sampling is not guaranteed to be bitwise reproducible.

```bash
for model in oss qwen; do
    python -m scripts.latent_hybrid.propose audit "$out/prompts" \
        "$inp"/*_t2_*/proposer_prompt.txt --model "$model"
done
python -m scripts.latent_hybrid.probe "$out" \
    "$inp"/*_t2_*/proposer_prompt.txt --workers 2
python -m scripts.latent_hybrid.train "$out" \
    "$inp"/*_t2_*/proposer_prompt.txt --workers 3
python -m scripts.latent_hybrid.early "$out" \
    "$inp"/*_t2_*/proposer_prompt.txt --workers 3
python -m scripts.latent_hybrid.replay "$out" \
    "$(jq -r .artifact_sha256 "$out/early/algorithm-oss-qwen.json")" --workers 3
python -m scripts.latent_hybrid.chain "$out" \
    "$(jq -r .artifact_sha256 "$out/early/algorithm-oss-qwen.json")" \
    "$(jq -r .artifact_sha256 "$out/recovery/archive-algorithm-oss-qwen.json")" --workers 3
python -m scripts.latent_hybrid.portfolio "$out" \
    "$(jq -r .artifact_sha256 "$out/early/algorithm-oss-qwen.json")" \
    "$(jq -r .artifact_sha256 "$out/recovery/archive-algorithm-oss-qwen.json")" \
    "$(jq -r .artifact_sha256 "$out/chain/archive-algorithm-oss-qwen.json")" --workers 3
python -m scripts.latent_hybrid.issue "$out" \
    "$(jq -r .artifact_sha256 "$out/train/sealed.json")" \
    "$(jq -r .artifact_sha256 "$out/early/algorithm-oss-qwen.json")" \
    "$(jq -r .artifact_sha256 "$out/recovery/archive-algorithm-oss-qwen.json")" \
    "$(jq -r .artifact_sha256 "$out/chain/archive-algorithm-oss-qwen.json")" --workers 3
python -m scripts.latent_hybrid.evaluate "$out" \
    "$(jq -r .artifact_sha256 "$out/issued/sealed.json")" --workers 3
python -m scripts.latent_hybrid.report "$out" \
    "$(jq -r .artifact_sha256 "$out/scored/sealed.json")" \
    "$inp"/*_t2_*/proposer_prompt.txt \
    --probed "$(jq -r .artifact_sha256 "$out/probe/sealed.json")" \
    --portfolio-ref "$(jq -r .artifact_sha256 "$out/portfolio/sealed.json")"
```

To include the 40 independent channel-only requests in the same HTML file,
also run [their replay](PHASE_C_LATENT_NAMES_CHECK.md#reproduction) and
append `--include-names` to the reporting command. The optional presentation
of that control and the retrospective comparison does not change the primary
summary. The latter comparison has its own training receipt.

The training decisions, initial rosters, recovery, revision and probe
are sealed separately. Issuing forecasts requires the first four hashes.
Only scoring and subsequent reporting use validation outcomes. For an
audit, read the hashes in the report and compare with the intended run
before accepting a recomputation. There is no test split in these commands.

### Recorded artifact identities

Compare the following SHA-256 values with the fields in `review/summary.json`
and the portfolio receipt. The last two lines are each their file’s
`artifact_sha256` field.

```text
frozen        0019551efd9c3ad9e685eea692118e2fc7546fb3445093dd8516081b39af43a1
training      19444cdc925410d4c229053283b758633a62494b6c591c92a19adbce54b4cdf9
construction  185c268925592ba104cb267da597025b7458ba15b1e770da591f965ce3ed3f82
recovery      87ebc1801f38a7b9860405dac29f2f88cb81a9d55e92255a80d712afc8c86ea0
revised       72ddafbd596298550807068f027737a86667da543ff5e99bf66bd94d295b5271
probed        f477e1a6b18aae0225324e35b2539c71a1509061ae161ba527a6749965b33ba2
issued        134949186251751683341cbb76b826058a44382de8406ae22eac8e35f4d8e90e
scored        5d20699b4a2b6577b03bb4f327947faf62659dcaa67c6261c7d3b608c33b6345
summary       afa6474b4ac2a60969e9705d56128fc9b7b659e39f708aa46d683d676caf1e68
portfolio     8bc99cbd016cc814eb0bd6fe59b8a4b008609eba1f49dc7f402a952a33f692ad
```
