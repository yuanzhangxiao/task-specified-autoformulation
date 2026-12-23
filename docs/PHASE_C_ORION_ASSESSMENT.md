# Blind assessment of one input's influence

Protocol 1, registered on 23 December 2026. This is an independent synthetic
development exercise. It does not use benchmark packets or official splits.
No constructor, proposed bank or inference result enters generation. One
complete submission is scored once. All strata and mechanism details are
withheld until that submission has been locked.

## Handshake

Use only `output/orion-assessment-20261223/manifest.json`, `protocol.json`
and `public/<id>.json`. The manifest maps opaque IDs to lowercase SHA-256
digests of the raw packet bytes. The protocol digest is the SHA-256 of the
protocol file bytes. It commits the manifest, private key, generator,
scorer and this description before publication. The system count is 144.

Each packet contains exactly `time`, `query`, `sd`, `a` and `b`. For each
panel, `x[event][channel][sample]` holds two exact input schedules and
`y[event][sample]` holds one measured output. The queried channel index
is zero-based. Use A for fitting or proposal and B for assessment under
the separately registered inference protocol. All events in a packet
have the same preparation, exact initial output and exact initial inputs.
Post-start noise is independent Gaussian across times, events and panels
with standard deviation `sd`. The grid is uniform over [0,1]. Inputs are
right-continuous and held constant from each sample to the next. A direct
effect sees the value at the sample. Any hidden state at that sample has
evolved under the preceding intervals.

Scientific labels refer to the noise-free system under allowable
counterfactual input changes, including histories absent from the packet.
Hold the other driver, observation time and preparation fixed.

- **N** means changing the queried input history cannot change the output.
- **C** means the queried input can affect the output but only through its
  current value. The other driver can have memory.
- **H** means a change to the earlier queried input can affect the output
  even after the current queried values coincide. A direct effect may coexist.

Do not infer the scientific label from sample support alone. Some systems
are deliberately indistinguishable on the available designs. Private checks
verify an explicit counterfactual contrast for active systems.

Submit one JSON object mapping every manifest ID to exactly three keys.
`keep` is a list of distinct surviving labels from N, C and H in any order.
`prob` is null or three finite nonnegative probabilities in N, C, H order
summing to one within 1e-8. The probability comparison and scientific
confidence set are separate outputs. `reason` is a string. Supply the
SHA-256 of the complete raw file separately. No extra rows, per-clause
refitting or post-submission changes.

## Predeclared scoring

One vote per packet. Show numerators and denominators, including undefined
rates when denominators vanish. Count every packet, including contradictions.

1. Record inclusion of the true class, set size, singleton correctness and
   ambiguity. An empty set fails inclusion and supplies no positive evidence.
2. For a false ban (true C or H), directional power requires a nonempty
   set excluding N. Also report that rate requiring true-class inclusion.
   Report the corresponding wrongful challenges for true N. Memory-only
   evidence requires exactly {H}. Report its power on true H and its frequency
   on true N or C.
3. Project the *same* set onto each nonempty proper subset of the three
   classes. A nonempty subset of the clause supports it, a nonempty disjoint
   set challenges it, overlap remains unresolved, and empty is inconsistent.
   These are logically related views, never independent replicates.
4. Report issued and withheld probabilities with all denominators. For
   issued probabilities use the mean sum of squared deviations from the
   true three-class indicator, range [0,2]. Each clause also has ordinary
   binary Brier loss for the sum of its constituent probabilities. No
   replacement values are assigned to missing probabilities.
5. Repeat descriptive measures by the preregistered private strata, family,
   truth and design-support category. For opposite-label pairs with the same
   distribution, report whether each set contains *both* possible labels.
   Count pairs separately. Conditional rates are descriptive. A selected
   subset's Brier score alone cannot demonstrate improved calibration.

The blind run uses separate private preparation, public release and scoring
commands. A resumed operation verifies prior receipts. A new public packet,
source change or different submission at the same root must fail closed.
Detailed generation code and the private study directory are reserved for
the independent scorer until the single submission is sealed.

## Independent custodian commands

Run from the repository root. Preparation prints both digests and creates
the private commitments. Release checks the supplied protocol digest before
making the packets available. Only the custodian should run these commands.

```sh
python -m scripts.orion_assessment.generate prepare
python -m scripts.orion_assessment.generate release --protocol "$PROTOCOL_SHA256"
python -m scripts.orion_assessment.score --protocol "$PROTOCOL_SHA256" \
  --submission "$SUBMISSION_PATH" --sha256 "$SUBMISSION_SHA256"
```

The last command requires the evaluator's single sealed submission. It
validates the full roster and records the exact submitted bytes before reading
the answer key. The aggregate report is `scored/summary.json`. For an
independent reproduction after unblinding, supply the same fresh `--root`
to all three commands. The private registration records Python and NumPy
versions. Exact regeneration also depends on floating-point library behavior.
