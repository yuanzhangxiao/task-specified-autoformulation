# Blind construction and specification assessment

Registered 23 December 2026. This development experiment addresses Priority 1
of [the paper gap analysis](PHASE_C_PAPER_GAPS.md). The evaluator supplies
fresh systems and a scoring rule independent of the constructor. No official
packets, old observations, model predictions or fitted models enter the generator.
The construction team registers its own search, decision rules, costs, failure
policy, statistical comparisons and error budget before opening B measurements.

## Common task

Given the initial output and all supplied schedules, predict a single signed
output. Determine which scientific restrictions on the queried driver can be
challenged. Use the same events, units, admissible equations and preparation
for each reading. The reading is a question about effective dependence. It
is never a hard filter on which competing hypotheses can be constructed.
An algebraic readout and a continuous state output are both allowed. The
response can include latent dynamics. Other drivers can also matter.

All quantities are dimensionless. Input channels may independently take
finite values in [-1.5,1.5], even when the observed design uses a smaller
set. They start at zero, are right-continuous and remain constant between
knots. A measured value at a switch can see the current input. States have
evolved under the previous levels up to that time. Each experiment starts
from the same preparation within its packet, including hidden states and the
exact output at zero. The public initial output from A also applies to B.
Measurement errors after the start are independent mean-zero Gaussian draws
over events, samples and panels, with known standard deviation `sd`.
They do not enter the dynamics or the schedules.

For fixed other histories, time and preparation, class N means the queried
driver cannot affect the noise-free output. C means an effect is possible,
but equal current driver values always imply equal outputs. H means some
earlier change can matter at a time with identical current values. The
three classes refer to allowed counterfactuals. A silent response on one
collection of schedules need not imply N. Failure to produce a candidate
has no power to refute its class.

## Three releases

The study root is `output/orion-constructed-20261223/`. Use only the public
documents and the files for the active stage. The protocol records SHA-256
hashes over exact file bytes. It binds source, design registration, all
responses, labels and the evaluation rules before publishing the first packet.

1. **Construction.** `manifest.json` maps each of 288 opaque IDs to the
   digest of `public/<id>.json`. The only keys are `time`, `query`, `sd`,
   `a` and `b`. The grid spans [0,1] with 16–32 uniform intervals. The queried
   input index is zero-based. A has 8–16 events and contains `x` and `y`.
   B contains only `x` for 16 events. Arrays are `x[event][channel][time]`
   with two or three channels and `y[event][time]`, including the start.
   B contains eight independent pairs matched on complete nonquery histories.
   Recover matches by equality, never by array order. Check which pairs
   change the query and which return to common levels before counting
   informative assignments. Some designs are deliberately uninformative.
   Fit each packet separately. Do not pool similar designs or infer labels
   from roster composition.
2. **Assessment.** Supply the file and raw SHA-256 of one externally locked
   A-only receipt covering the complete bank roster, methods and ranking
   rules. Its semantic completeness is the construction team's responsibility.
   The custodian binds these bytes before releasing `b.json`. This maps each
   ID to `{"y": [[...], ...]}` in the original B event order. `b-release.json`
   binds the public manifest, protocol, bank receipt and B file. No change
   to the A fits, selected procedures or ranking models is allowed.
3. **Scoring.** Supply one final submission file and raw SHA-256 including
   every registered arm. Use `{"methods":{"name":{"id":{"keep":["N","C","H"],"prob":null,"reason":"..."}}}}`.
   Method names may contain ASCII letters, numbers, underscores and hyphens.
   Each arm covers exactly the manifest. Record failed eligibility or
   unresolved conclusions explicitly. `keep` has distinct members in any
   order, `reason` is text and `prob` is null or a probability vector in N,C,H
   order with sum within 1e-8 of one. Lock all decisions before unblinding.
   No second submission. The answer key and block metadata are private
   until this final step.

## Independent descriptive analysis

One packet is one vote. Include every arm and failure. Reuse the
[first blind study's definitions](PHASE_C_ORION_ASSESSMENT.md) for inclusion,
ambiguity, contradictions, singleton correctness, conditional Brier scores,
false-ban detection, memory detection and all six nontrivial clause
projections. An empty set fails inclusion and supplies no positive evidence.
A null probability is withheld and never assigned an artificial score.
Count one reward unit for a nonempty set excluding N when C or H is true,
plus one for exactly H under H. Report false exclusions separately. Report
eligibility and computational effort from the separate locked construction
receipts. They cannot be deduced from the size of the surviving set.

The packet roster is balanced across N, C and H. Some blocks contain two
opposite labels with exactly the same observation law on both panels.
Their measurement draws are independent. Verify the equality before adding
noise, and check whether each decision preserves both possible labels.
Group descriptive results by class, mechanism family, design stratum and
support. Report paired transitions and reward changes for each method pair
on common packets. Retain block IDs for independent uncertainty analyses.
Do not treat the same design twice as independent evidence. Overlapping
queries on a single packet are also dependent. The synthetic coverage
frequencies describe this design and do not certify a posterior, an
equation structure or performance on previously scored tasks.

## Custodian commands

Run these steps only in order with externally supplied locks. The default
root is the registered study. Use a fresh `--root` to replicate after scoring.

```sh
python -m scripts.orion_constructed.generate prepare
python -m scripts.orion_constructed.generate publish --protocol "$PROTOCOL_SHA256"
python -m scripts.orion_constructed.release --protocol "$PROTOCOL_SHA256" \
  --bank "$BANK_PATH" --sha256 "$BANK_SHA256"
python -m scripts.orion_constructed.score --protocol "$PROTOCOL_SHA256" \
  --bank-sha256 "$BANK_SHA256" --submission "$SUBMISSION_PATH" --sha256 "$SUBMISSION_SHA256"
```

Resuming verifies the locked bytes. Floating-point library differences
can prevent byte-identical reproduction on another platform. The final
report is `scored/summary.json`. The separate private design and labels
are `private/registration.json` and `private/truth.json`.
