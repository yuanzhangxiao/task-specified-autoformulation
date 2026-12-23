# Whole-event exchangeability stress study

This independent synthetic exercise follows the first blind assessment.
It was motivated by coverage problems with correlated errors. It neither
rescores that panel nor changes the original protocol. No official records,
simulator, language model or estimation procedure enter the generator.

## Blind interface

Use only `output/orion-exchange-20261223/protocol.json`, `manifest.json` and
`public/<id>.json`. The manifest maps opaque IDs to SHA-256 digests of the
exact packet bytes. The protocol binds the manifest, private design, answer
key, source files and this scoring plan before publication. The custodian
reserves the implementation and private files until submission.

Each packet contains only `time`, `query`, `sd`, `a` and `b`. Each panel
has 16 events, two exact inputs in `x[event][channel][sample]`, one noisy
output in `y[event][sample]`, and common exact starts. The zero-based query
selects a single driver. Inputs are held constant on each interval, with
right-continuous readout. The hidden state at a switch reflects the preceding
interval. Use panel A for proposal, B for assessment. Assess each packet
alone, with no alignment, pooling or tuning across packets.

N means no effect of any queried history. C means active dependence on its
current value alone when other inputs, preparation and observation time are
fixed. H means at least one pair of histories can differ in response after
the queried values coincide. These classes concern the noise-free response.
The other input can have its own memory. The supplied `sd` is the marginal
standard deviation at every post-start sample, including the stress control.
It does not specify an independent Gaussian likelihood.

Submit the exact JSON bytes and their SHA-256 once, before any unblinding.
The original mapping from every packet ID to exactly `keep` (a subset of
N,C,H as a list), `prob` (null or a probability vector in N,C,H order),
and `reason` (a string) is accepted. For a matched comparison, put complete
mappings for every preregistered method together in one object of the form
`{"methods":{"method_a":{...},"method_b":{...}}}`. Use distinct method
names made of ASCII letters, digits, underscores or hyphens. Every method
is validated before any answers are read. There is no later second submission.

## Design and scope

The design crosses four synthetic system families, two strengths of returning
pulses, three truth classes and eight repetitions with five measurement laws.
All system parameters, schedules, opaque IDs and observation draws are fresh.
There are 192 independently generated underlying tasks, each measured five
ways, for 960 packets. Each block holds the dynamics, truth, starts, schedules
and innovation draws fixed across comparisons. A and B have independent
draws. No packet is selected by its apparent difficulty or a fitted score.

Each panel has eight disjoint pairs. The other input is identical within a
pair. One queried history stays at zero and its partner changes temporarily
before returning to zero. Under N the clean outputs coincide throughout.
Under C they coincide wherever the current inputs agree. For a memory claim,
only the latter comparison times support the no-memory null. A whole-event
permutation must keep those coordinates together. Choosing times based on
the assessment noise, or allowing unequal-mean coordinates to enter that
null comparison, would need separate justification.

The exchangeable conditions include independent Gaussian, strongly
correlated Gaussian, heavy-tailed and nonstationary errors. In each, the
conditional error vectors for distinct events within one packet are
independent with identical laws. These laws do not depend on assignment.
Thus the pair swaps act on identically distributed vectors under the relevant
null, although individual time samples need not be exchangeable. A separate
negative control breaks this assumption through the conditional measurement
law, retaining zero conditional mean, the same marginal variance, exact
starts and the original scientific class. Both variation of the covariance
and an asymmetric component matter here. Unequal variances alone need not
invalidate a test on symmetric paired differences. Exact distributions
and stream definitions are registered in the custodian's simulation module.

## Registered summaries

Use the first assessment's metric definitions. Record true-class inclusion,
empty and singleton sets, ambiguity, false-ban power including its
truth-preserving variant, wrongful ban challenges, H-only power and false
memory claims. Empty sets fail inclusion and provide no affirmative evidence.
Project the same surviving set onto all six nontrivial clauses. Report issued
and withheld probabilities, three-class sum-of-squares Brier and binary
clause Brier only where issued.

Report each noise law and its intersections with strength and true class.
Pool the exchangeable conditions separately from the deliberate violation.
For within-system changes versus independent noise and any between-method
comparisons on identical packets, count both directions of change for truth
retention, detecting an active query, detecting memory and the corresponding
false claims. Preserve ties. These comparisons are descriptive, with no
ranking, retuning or selection after unblinding. Pooling over related packets
or clauses does not produce independent statistical replicates. A stress
failure outside the assumptions is not a counterexample to a conditional
guarantee. Finite success does not prove that guarantee either.

## Custodian reproduction

From the repository root, the following commands register, disclose and
score the panel in separate steps. Pass a fresh `--root` to every step to
reproduce after unblinding. Existing files are verified on resume.

```sh
python -m scripts.orion_exchange.generate prepare
python -m scripts.orion_exchange.generate release --protocol "$PROTOCOL_SHA256"
python -m scripts.orion_exchange.score --protocol "$PROTOCOL_SHA256" \
  --submission "$SUBMISSION_PATH" --sha256 "$SUBMISSION_SHA256"
```

The private registration includes Python and NumPy versions. Exact byte
reproduction also depends on numerical libraries. The report is written
to `scored/summary.json` after locking the complete submission.
