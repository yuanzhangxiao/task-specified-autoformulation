# Can a model suggest a latent role without the mechanism request?

Exploratory, 24 December 2026. This diagnostic is separate from model
fitting and the paired comparison. Its predictions never enter the numerical
search. The T2 public instructions describe the delayed mechanism explicitly.
A match in the main experiment therefore cannot distinguish reading a required
path from proposing it independently.

Show only the names and broad data roles of the public channels. Exclude all
descriptions, mechanism statements, task identifiers, trajectory values,
previous replies and fitted models. Use the original named and anonymous
interfaces, in digest order within each channel role, with no mapping supplied
between them. Deduplicate identical packets before sampling. The two versions
retain their original spellings, which may themselves contain hints. This
contrast does not randomize presentation or establish causality.

For each model, document and seed 100 through 104, request up to four
hypotheses, including the option of returning none. Ask the proposer to choose
a direct link or a dynamic intermediate independently for each. Use guided
JSON in both arms with the same upper limit as in the main run. Treat a
malformed or truncated answer as a miss. Assess exact driver and immediate
recipient, the reduced sign when the role implies one, and an explicit
memory choice for delayed removal. Report by document and model. Separately
report whether both task routes were suggested with the appropriate directions
and dynamics. A plain pathway can be direct or delayed. Only the evaluator
uses the public mechanism record to score a proposal.

These are measures of *nominating* one possible local realization of an
obligation. Other realizations are possible. No biological claim is declared
true by this diagnostic. The named document includes suggestive abbreviations,
and models may recognize a familiar system from pretraining. The anonymous
case tests a lack of evidence and is not expected to identify physical meaning.

## Results

All 40 responses passed the schema. Each named row has five responses.
Each anonymous row pools the five easy and five hard responses. For the
delayed role, in easy a match is a positive effect of insulin on disposal
and in hard it is a negative effect on glucose change. Scoring the dynamics
requires the model to nominate a hidden intermediary as well.

| Model | Public channel names | Correct pair and sign | Also delayed | Both public roles | No hypotheses |
|---|---|---:|---:|---:|---:|
| GPT-OSS-20B | Named easy | 1/5 | 1/5 | 1/5 | 0/5 |
| Qwen3.8-27B | Named easy | 1/5 | 0/5 | 0/5 | 0/5 |
| GPT-OSS-20B | Named hard | 1/5 | 0/5 | 0/5 | 0/5 |
| Qwen3.8-27B | Named hard | 5/5 | 3/5 | 3/5 | 0/5 |
| GPT-OSS-20B | Anonymous | 0/10 | 0/10 | 0/10 | 3/10 |
| Qwen3.8-27B | Anonymous | 0/10 | 0/10 | 0/10 | 10/10 |

A route match can conceal a scientific error. On named hard, two of the
three successful Qwen proposals called the hidden mediator `Uii`. The
third referred to `Uii` in the predicted consequence. In the complete
public text, `Uii` is already a supplied insulin-independent contribution.
In the named easy GPT-OSS match, the suggested name was `U`, already an
observed target. A safe implementation should give every latent a fresh
internal identifier, record the proposed name separately and flag collisions
with observed quantities. It should never change a supplied quantity into
a hidden state based on a proposed name.

This diagnostic removes the very information needed to resolve many of
the anonymous cases. An empty response can be scientifically appropriate.
The counts describe coverage of the specified roles under partial information.
They do not measure whether an unidentified latent quantity exists.

## Reproduction

Use the [parent experiment's environment and variables](PHASE_C_LATENT_HYBRID.md#reproduction).
The following makes four packets containing only the permitted column
names and their roles. The launcher runs the guided condition exclusively.

```bash
for model in oss qwen; do
    python -m scripts.latent_hybrid.names stage "$out/names" \
        "$inp"/*_t2_*/proposer_prompt.txt --model "$model"
    (cd "$out/names/$model" && shasum -a 256 plan.json worker.py names_mode.py run.sh > SHA256SUMS)
done
```

Transfer those four files plus `SHA256SUMS` to a distinct new directory
per model on ACES. Use the same container and model snapshots as the main
experiment. From each new directory submit once with
`sbatch --parsable --time=00:55:00 --output=worker.log run.sh "$PWD"`.
Place the returned `calls.jsonl` beside the matching local manifest. The
standalone summary can be reproduced for each model from these receipts.

```bash
for model in oss qwen; do
    python -m scripts.latent_hybrid.names audit "$out/names" \
        "$inp"/*_t2_*/proposer_prompt.txt --model "$model"
done
```

Pass `--include-names` to the report command in the parent experiment
to show this table and its unverified free-text explanations. The original
training decisions and the primary numerical summary are unchanged.
