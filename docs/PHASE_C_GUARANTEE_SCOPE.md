# Which graph requirements does the guarantee cover?

[Theorem and assumptions](PHASE_C_ORDERED_THEORY.md) · [Controlled results](PHASE_C_ORDERED_RESULTS.md) · [Frozen forecasts](PHASE_C_FORMAL_TEST.md)

**The guarantee protects a true statement from being challenged by mistake.**
It applies when a restriction on a graph implies an observable equality that
our test checks. Arbitrarily many internal states and nonlinear equations can
sit between the queried input and output. The number of states is not the
limitation. The issue is what the measurements can distinguish.

## Two questions the procedure can ask

Compare two experimental runs at the same time. They must have the same
initial preparation, including hidden starts or the arguments determining
them. Match the context and the full histories up to that time of all other
supplied inputs and auxiliary signals. Now vary just the external input $u$.

| Restriction | What must hold for the noise-free target $y$? | What would count against it? |
|---|---|---|
| There is no route for $u$ to affect $y$, including through initialization. | The two outputs agree even when $u$ differs. | A reproducible difference attributable to varying $u$. |
| Only the current value of $u$ can matter. | The outputs agree whenever the current values of $u$ agree. | An earlier pulse still changes the output after $u$ returns to the control level. |

These tests leave a set $D$ of possible behaviors. N means no effect, C means
an effect of the current input only, and H means earlier input values can
matter. The possible outputs are $\{N,C,H\}$, $\{C,H\}$ and $\{H\}$.
A failure to detect an effect leaves that question open. If two inputs always
move together, the observations may tell us nothing about either one alone.
The target itself can retain history, as in $\dot y=u-y$.

For **one prespecified input and target**, the registered risk limit was
$\alpha=0.025$. Under the assumptions below, the chance over repeated
measurements and test randomization of excluding the true behavior is at
most 2.5%. All five readings of the same experiment use this one set $D$.
A separate family adequacy warning had a further 2.5% allowance in the
Gaussian experiment. The 5% joint upper bound requires both sets of assumptions.

- Construct the predictive scores on separate events. Use the assessment
  events once, with an exogenous design and accurately supplied signals.
  The shared dynamics must have a well-defined response to those inputs.
- Use the stated Gaussian measurement law with known covariance, or the
  separate permutation procedure under exchangeability of whole error
  trajectories within matched groups. In the latter procedure the other
  histories must match over the **whole** event. The two calibrations have
  different requirements. Unknown, unequal hidden starts can invalidate both.
- An inaccurate predictive equation can cost detection power while preserving
  this error bound. The bound gives neither a probability that a particular
  fitted model is correct nor a guarantee of finding a missing pathway.

In the [blind experiment](PHASE_C_ORDERED_RESULTS.md) the true behavior
survived in 143 of 144 cases. Only 16 had a single possibility left, with one
error. The procedure identified history dependence in 12 of 12 relevant
strong returning pulses and 0 of 12 sustained steps. Those counts illustrate
the importance of design. They are not guaranteed detection rates.

## A useful corollary for graph requirements

For a requirement $R$, give a set $S(R)$ containing **every** behavior
allowed by any admissible model satisfying $R$. Extra possibilities are
safe but reduce power. Do the same independently for its negation. The
two sets may overlap. For a fixed experimental question,

- challenge $R$ if $D\cap S(R)=\varnothing$,
- support $R$ if $D\cap S(\neg R)=\varnothing$,
- otherwise retain both possibilities.

If the true system satisfies $R$, its behavior lies in $S(R)$. Challenging
$R$ therefore requires dropping the true behavior from $D$. The same
argument with $\neg R$ handles false support. **Every incorrect conclusion
deduced this way from the same set implies the same coverage failure.**
This extends the error bound to any number of such logical deductions.
The proof requires sound implications for the real system. Reading off
behavior from a short list of fitted candidates can miss valid alternatives.

For example, the absence of every directed path implies N, assuming all
causal routes are represented. Seeing $D=\{C,H\}$ can contradict that ban.
Forbidding only the direct edge still allows indirect effects. Nor does a
drawn edge alone require an effect if cancellation is possible.

For several prespecified input and target pairs, allocate limits
$\alpha_i$ with $\sum_i\alpha_i\le\alpha$. With probability at least
$1-\alpha$, **all** true behaviors then lie in $\prod_i D_i$, by the union
bound, even for dependent comparisons. The same disjointness rule applies
to sets of behavior vectors. For example, a claim that at most one of two
inputs matters is challenged when both no-effect classes are excluded,
provided the comparisons really vary each input separately. Simply running
two 2.5% tests does not give a joint 2.5% guarantee. This is a corollary,
not a second experiment on the official test data.

## Why an internal route may be impossible to identify

Consider a single supplied input, all zero starts and only $y$ observed.
In the first graph every path from $u$ to $y$ goes through $x$.

$$
\dot x=u-x,\qquad \dot z=x-z,\qquad \dot y=z-y.
$$

Set $w=x+z$. Exactly the same response for every input is given by

$$
\dot x=u-x,\qquad \dot w=u+x-w,\qquad \dot y=w-x-y.
$$

Now there is a path $u\to w\to y$ bypassing $x$, and $x$ occurs directly
in the output derivative. The outputs are identical because $w-x=z$.
With the same measurement law, any decision using only $u$ and $y$ has
the same distribution under both systems. A rule that wrongly challenges
the first graph at most 2.5% of the time can challenge that restriction
under the second at most 2.5% of the time too. Observing or intervening
on more variables, or imposing independently justified structure, can
change what is identifiable.

The project also checks whether a **given candidate graph** contains a
required path. That is a deterministic check of the submitted equations.
Whether the actual physical system needs that path is a different question.
The official forecast suite left the scientific judgments unresolved.
