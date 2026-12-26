# Independent equation controls

A development check of the numerical part of the procedure. These are six new analytic examples authored to exercise each new operation. The process types and output domains are supplied as typed inputs here. No model parameters, latent initial values, function choices or equations are given to the search. This does not test interpretation. It is a check of the intended inductive biases, with close alternatives outside the vocabulary. It is neither an independent benchmark suite nor a tuning loop.

Each row below defines two independent synthetic systems. Time runs from 0 to 60. The common starting values and process laws are visible to the data generator alone. \(\operatorname{asinh}\) denotes the inverse hyperbolic sine. In the rightmost column \(\arctan\) is excluded from the constructor.

| Mechanism supplied | Generating equations | Starts | First shape | Second shape |
|---|---|---|---|---|
| Accumulation and opposition | \(\dot y=0.38u-0.25y-0.5f(z),\ \dot z=0.45y\) | \(y=0.3,z=0.07\) | \(f(z)=\tanh z\) | \(f(z)=\arctan z\) |
| One shared loss | \(\dot y=0.45u-0.16y-v,\ \dot z=0.15+0.06y-0.13z-v\) | \(y=0.55,z=0.9\) | \(v=0.18yz\) | \(v=0.32z\arctan(1.2y)\) |
| Sustained return | \(y=0.5\exp(z+0.8[f(u)-f(0.8)]),\ \dot z=0.17-0.34y\) | \(y=0.5,z=0\) | \(f(u)=\operatorname{asinh}(u/0.8)\) | \(f(u)=\arctan(u/0.8)\) |

Use eight training events including a control and three unseen schedules per system. Fix these schedules before fitting. Supply the same delayed path contract, with target feedback permitted, and the same process revision method as in the development study. Start with the ten coupled-search alternatives from the earlier deterministic constructor, with two starts each and no human-provided parent. Use identical limits of 108 evaluations on all new fits. Retain these fits, then compare refitting them with revising their structure under matched budgets. Score from measured initial output only, on the training variance and the same observation knots except the start. Issue all predictions, reporting any fallback. The first three laws are representable by the extended vocabulary. This does not ensure their nomination, fit or selection.
