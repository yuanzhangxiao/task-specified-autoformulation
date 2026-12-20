# Which changes require a different graph?

Follow-up to the [budget comparison](PHASE_C_FAMILY_SEARCH_PROTOCOL.md).
The broad and staged training fits and the two grouped omission summaries
were known when this control was proposed. It is diagnostic.

The original equation graph has the following permitted arguments.

| Derivative | Arguments |
|---|---|
| Stored input, \(\dot m\) | \(u,m\) |
| Activation, \(\dot x\) | \(u,m,x,v\) |
| Inhibitor, \(\dot v\) | \(u,m,x,v\) |
| Measured output, \(\dot y\) | \(m,x,v,y\) |

Define the graph by allowed arguments, before estimating coefficients.
A fitted coefficient can approach zero. This experiment makes no claim that
all permitted influences are large, individually identifiable or causal.
The two coordinates of each product factor \(M,Q\) use \(m\) and \(u,m\),
respectively. A change to common speed affects both internal equations.
For each possible addition take the union of its argument sets and subtract
the existing arguments of every affected equation.

* Search the additions whose set difference is empty. This permits 119
  changes without introducing a new arrow.
* Separately search the remaining 25 additions. Each one permits activation
  or the inhibitor, or both, to modulate the storage rate. This tests the
  usefulness of editing those connections in the same bounded grammar.
  No extra storage or free initial value is proposed.
* Compare both searches with continuing the fit, the complete grammar
  and opening the complete grammar in stages. Same starting fits, local
  ranking, six rounds, two trials per round, 180 objective calls per
  trial, original mesh and same admission tests. This is a menu restriction.
  Adding a graph edge always needs a functional form. Differences do not
  yield an additive or unique decomposition of error. Greedy search over a
  larger menu can perform worse with the same budget.

Primary quantity is full training fit. Separately assess the same two
partitions, retaining all rows and excluding future targets from the
prediction interface. Check the method on the independent development
controls. Keep any extra numerical checks separate.
