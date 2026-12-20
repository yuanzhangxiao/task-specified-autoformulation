# One graph under several possible readings of a schedule

20 December 2026 · Follow-up to the [notation experiment](PHASE_C_GRAPH_RENAMING.md)

If an input name conveys semantics, replacing its spelling can change the
information in the prompt. A modeler can still ask whether *one graph*
would meet a requirement for every possible interpretation of that input.
This is particularly useful when the input can affect an output indirectly.

## Rule

The [optional procedure](../scripts/graph_choice/bindings.py) operates only
after the existing constructor has retained a numerical reference because
it could not interpret the specification. It requires an affirmative causal
path from a schedule to a uniquely identified target. The
[grammar](../scripts/graph_choice/role_options.py) accepts one unbound
schedule reference, one to three declared external inputs and the existing
positive requirements. A directness or sign constraint, a missing explicit
symbol, a second unresolved relation or a conflicting input instruction
is outside this operation. An unrecognized description stays unresolved.
This does not handle general natural language.

Let \(H\) contain every assignment of that reference to a declared input.
This is a conditional assumption about the command, not an inference that
the user meant a particular variable. For each \(h\), validate the role
assignment against the **original** statement. The assignments must agree
on the other roles. Compile the union of their required clauses, keeping
each disjunction intact. Require agreement with the existing public reader
on the combined clauses and domains. All projections are in memory.

For a fixed family and fixed scopes, the graphs that meet the combined
clauses are exactly
\[
   \{G:\ \forall c\in\bigcup_{h\in H} C_h,\ G\models c\}
     = \bigcap_{h\in H} \{G:\ \forall c\in C_h,\ G\models c\}.
\]
Both sides require the same conjunction, so the equivalence follows by
expanding the two universal quantifiers. For example, an interaction
\(b\to y\to x\) and another path \(a\to x\) cover both possible assignments
of an input-to-\(x\) requirement. No direct \(b\to x\) term is implied.
This is a sufficient conservative decision when one reading is intended.
It can require a needlessly complex graph or reject every candidate.

Compile each of \(h\) possible bindings, fit the graph family once and
audit every fitted graph after numerical inactivity checks. With \(T\)
trials, \(L\) total clause literals and a precomputed set of supported
paths per trial, the final comparisons cost \(O(T L)\) membership
operations. Graph generation, fitting and reachability have separate
costs. The equivalence does not establish that fitting finds a graph or
that nominal paths create quantitatively correct effects.

Use the existing [compact proposal and training protections](PHASE_C_SHARED_GRAPH_CHOICE.md).
An invariant additional input does not justify estimating its gain.
If it is required for a common binding, preserve the reference and record
the lack of variation. A graph with a missing required path cannot qualify
in this comparison, even when numerical forecasting ordinarily permits
a warning. A new graph is a numerical option. Leave scientific support and
the meaning of the schedule unresolved and keep the old assessment visible.

## Results with all training events

Before any fit changes, the eligibility condition excludes all 140 earlier
full and omission cases, all 32 grouped comparisons and all six earlier
synthetic transfer fits. This is a check of the recorded decision fields.
No earlier graph is displaced. On the two *renamed* packets that lost
their interpretation, use a fresh root and train from scratch.

| Masked task | Admissible fitting stages out of 135 | Earlier masked NMSE | New masked NMSE | Largest change versus original names in fitting SD |
|---|---:|---:|---:|---:|
| First two-output pulse task | 123 | .083387 | .003655 | 2.86e−14 |
| Perturbed pulse task | 132 | .112359 | .007190 | 1.45e−14 |

These are fits, not forecasts of new events. There are up to three
coefficient stages per graph, so this is not a count of distinct
scientific explanations. On the 32 fitted trajectories the primary
predictions agreed to numerical precision. The two source interpretations
remain open. Both decisions and all curves reproduced exactly on resume.

## Reproduce

Use the [primary environment](PHASE_C_SHARED_GRAPH_RESULTS.md). One new
public task requires a prompt and training rows. The prediction file takes
start values and available forcing only.

~~~bash
python -m scripts.graph_choice fit --check-bindings --root "$FIT" "$PACKET"
python -m scripts.graph_choice predict --root "$FIT" --out "$OUT" "$REQUESTS"
~~~

To reproduce the change of notation, use this small driver in a new
directory. The original benchmark and original decisions remain unchanged.

~~~python
from pathlib import Path
from scripts.graph_rename.fit import public
from scripts.graph_choice import bindings, policy
from autoformalism.research.integrated_forecast import inputs

root = Path("renamed-fit")
text, train, mapping = public(Path("original-public-directory"))
policy.train(root, text, train)
bindings.review(root)
result = bindings.predict(root, [inputs(row) for row in train])
~~~

For a second test run the same command below on the two affected
public directories. Supply the original set of sealed forecasts as the
comparison only after fitting. Every complementary fit and binding
decision is locked before issuing the requests, and all forecasts are
sealed before scoring.

~~~bash
python -m scripts.graph_rename.omissions --root "$STUDY/binding-omissions" \
  --previous "$STUDY/joint" --workers 3 "$@"
~~~


## Withholding whole training events

Each cell covers 16 requests. The last two columns use the same altered
public text and training values. The new procedure fits once per subset,
with all decisions sealed before scoring.

| Task | Original symbols | Neutral symbols | Neutral plus binding check |
|---|---:|---:|---:|
| T2 hard | .005755 | .113406 | .026367 |
| T2 hard, perturbed | .012182 | .168746 | .038740 |

Six training complements yielded a common graph. Together they cover
24 of 32 requests. The original and new predictions agreed within
1e-8 fitting SD on 20. In the perturbed task a graph passed the
comparison against the masked numerical reference on four requests
where the original procedure retained an earlier graph. Their mean
NMSE changed from .008103 to .006602. The original parent matters even
when the same graph is available.

Each of the other two fitting complements lacked variation in one input.
The stricter rule kept a numerical reference for those eight requests.
The original procedure could forecast with a warning about the missing
input. Its better error, .001815 versus .084264 and .011741 versus .119477,
exposes the cost of requiring every branch to be supported. Conditional
forecasts with an unresolved gain remain possible.
See [indistinguishable pathways](PHASE_C_UNEXCITED_PATHS.md).
Repeating all fits and scoring reproduced
`621c75a8d2527572dd7a0b153c77e74a0805dfa0f7674393a7e1e04d8ccd2d8f`.

## Another two-output system

Retain the eight fitting and four forecast schedules of the [rational
response](PHASE_C_GRAPH_TRANSFER.md). Give it a less specific statement.
Use the same two presentations of the units, replacing the bracketed
fields below with the channels from `graph_transfer_check.names`.
The second presentation changes units and labels together.

~~~text
The primary objective is to recover the following task-required mechanisms:
- a causal pathway through which excitation timing and excitation amplitude contribute to the observed bulk deflection.

Target channels:
- {x}(t): primary signed target representing bulk deflection [unit: meter]
- {y}(t): signed displacement [unit: meter]
Supplied auxiliaries:
- none
Declared external inputs:
- {a}(t): applied force [unit: newton]
- {b}(t): applied load [unit: newton]
Use these supplied inputs in continuous-time equations.
~~~

Use `example("response", alt, i, answer=True)` for each fitting event
and `answer=False` to construct requests. Score all four against the
same generator with `answer=True` after locking both sets of predictions.
Mean NMSE decreased from .023823 for the numerical reference to .016720
for the common graph. It improved three of four requests in each
presentation. With the original precise specification the selection
procedure was able to find a better model (.001415). The exercise shows
the cost of the ambiguity and of narrowing the available models.
It is not an independent test. Score record
`e3259809ce81ff003ac2d68a38fabd604c1e9e35987faff6d2b83b266e48411c`.
