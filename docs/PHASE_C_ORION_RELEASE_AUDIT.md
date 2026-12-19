# Numerical audit of graph release 2

**Keep the frozen scores and qualify the claims.** I found no use of omitted responses in selection and no case-name lookup in the public fitting dispatch. However, an ordinary issuance can miss a literal hidden-state requirement, exhibit zero net transmission or violate a sign restriction. Conversely, an abstention can occur when feasible coefficients exist. Do not use either outcome alone to label an equation scientifically correct or impossible.

I reviewed release `1b06050bbb945991888c9d89ad68f1e1f6e80382` against the [registered transfer procedure](PHASE_C_GRAPH_TRANSFER_PROTOCOL.md). Every example below uses new synthetic training records. No official or challenge data were inspected. No release file, threshold or submitted prediction changed. These are existence examples. They cannot estimate prevalence or change the ranking of any evaluated policy.

## Findings

Severity refers to the consequence for a claim when a failure occurs. Code locations below refer to the frozen revision.

### High priority for scientific interpretation

1. **A measured state can satisfy “through a hidden state.”** With both a and b measured, the continuous fit issued an ordinary forecast for u → a, a → b, and u → b through a hidden state. It recovered a′ = −2.9a + u and b′ = −3.1b + a to high precision. Maximum replay error was 1.5e−11. There were zero hidden states. [The parser](../scripts/graph_release/language.py#L124) maps both “memory” and “hidden state” to `delayed_path`. [The graph](../scripts/graph_release/topology.py#L108) accepts any intermediate state distinct from the endpoints, including [a measured dynamic target](../scripts/graph_release/flow_terms.py#L107). Keep separate predicates for memory and a path through an unobserved dynamic state. Check the requested predicate on the final graph, including alternatives.
2. **Nonzero edges can cancel across equations.** The fixed fit issued Δa = Δu + Δv and Δb = Δa − Δu, where Δ means change from the initial value. It accepted “u must affect b”. Replacing five samples of u changed a by up to 0.414903 and b by only 2.22e−16. Substitution gives Δb = Δv. [Local activity](../scripts/graph_release/construct.py#L162) checks certain cancellations within one equation. [Gain sensitivities](../scripts/graph_release/flow_solve.py#L363) measure response to changing coefficients. Neither establishes net response to an input. Keep reachability as a necessary condition. Check the composed transfer for linear models separately from the initial map. For nonlinear models report positive intervention witnesses, leaving unresolved effects explicit.
3. **A computed Gaussian likelihood bound can be too low.** For twelve identical constant target curves with declared SD 1e−12, the prompt forbids an input that has no effect. Setting the common level to 10000.0 gave log e = −0.095308 and an unresolved test. Setting it to 10000.000000000004 gave log e = 23.904692, `prohibition_contradicted` and an abstention. Each of the two assessment groups contains six identical readings. The maximum log likelihood relative to the shared constant is exactly zero. [Summing standardized levels](../scripts/graph_release/budget.py#L31) around 1e16 before subtracting their group center incurs a two-SD rounding error per reading. The computed log upper bound becomes −24. This is an extreme precision regime. It invalidates this numerical decision without refuting the real-arithmetic argument. Center within groups before scaling, difference predictions and observations before division, and withhold an exclusion if the numerical margin is uncertain.

### High priority for literal sign guarantees

* **Returned values can be negative.** [Continuous replay](../scripts/graph_release/flow_solve.py#L339) permits −1e−10 in normalized units. With a training scale of 3e11 this permits −30 in output units. Starting the restricted output at zero, with a small negative unrestricted driver, returned all 32 subsequent readings below zero, reaching −12.2592. A larger negative driver triggered rejection. The fixed path uses −1e−10 in output units. Document one unit-aware tolerance policy, report actual minima and check the exported arrays. For strict contracts reject a genuine violation.
* **Dense samples do not establish continuous positivity.** The fixed fit issued y = u² − 0.001 on a trajectory whose linearly interpolated input traversed 1 to −2. The returned minimum was 0.999. The exact minimum is −0.001. Inserting a knot at u = 0, preserving the input function, caused rejection. [Fixed replay](../scripts/graph_release/basis.py#L285) checks a finite grid. For this readout check interior stationary points. In general certify intervals or limit the claim to the grid.

### Medium priority for optimization and reproducibility

* [Fixed gain fitting](../scripts/graph_release/construct.py#L252) solves unconstrained least squares before applying the feasibility tests. With u = [0, 1], y(0) = 10 and three end readings 10, 10, 11.8, the error bound of 1 allows any gain in [0.8, 1]. The least-squares gain 0.6 misses the last reading by 1.2. Both fixed searches returned `exhausted`, then the continuous extension abstained. A gain of 0.9 passes with the same one-term equation. Try linear feasibility for pointwise bounds or convex norm constraints for event losses before revising a structure. A finite search certificate covers the nominated supports and their admission routine, conditional on the retained upstream equations. It gives no global parameter certificate.
* [Continuation](../scripts/graph_release/flow.py#L74) puts two optimizer calls inside one exception handler. A second-call exception can discard an already accepted first refinement. A valid second fit with slightly higher mean can also lose to an invalid first fit. These are code-path risks. I did not observe their frequency. Preserve each verified checkpoint, rank feasibility first and carry incomplete work separately. An issued model has passed its route’s empirical gates. [Optimizer termination](../scripts/graph_release/flow_solve.py#L332) is neither required by those gates nor sufficient for global optimality.
* [Continuous prediction](../scripts/graph_release/flow_solve.py#L407) sets one RK step count from the largest gap in a batch. Adding an unrelated event with tripled times changed the first event by up to 10.8942 at scale 3e11, about 3.6e−11 normalized. A large gap may also reject an entire batch. Use one event per call as in [challenge prediction](../scripts/graph_release/challenge.py#L103), or choose grids per event. Distinguish learned linear interpolation from held input. Interpolation uses the next supplied knot and requires a known forcing schedule.

## Scope and controls

* Use `python -m scripts.graph_release.pipeline` for release 2. The package [default CLI](../scripts/graph_release/__main__.py) calls release 1. [Dispatch](../scripts/graph_release/release.py#L52) uses the public contract. Continuous widening is reserved for qualifying portable refusals. Protected and signed routes use a different roster. There are real domain priors. The legacy reader includes a [temperature balance in kelvin](../src/autoformalism/research/common_prompt.py#L97), a [directed storage balance](../src/autoformalism/research/common_prompt.py#L195) and [stock and regulator roles](../src/autoformalism/research/role_constraints.py#L62). The [paired storage roster](../src/autoformalism/research/integrated_roster.py#L167) has dedicated outlet laws. Distinguish absence of task-ID dispatch from absence of domain-specific knowledge.
* On an invented portable packet, a file-open hook saw only `proposer_prompt.txt` and `train.json` under the public input folder. Future target arrays, a vector in a scalar initial slot, and an output inserted into the declared input group were rejected. The reader checks layout and training IDs. It relies on the producer to ensure that exogenous channels are genuinely available. The audit covers the interface. Data provenance requires independent checks.
* In an eight-event Gaussian control, I kept all assessment designs and initial readings fixed and changed only post-start assessment targets. The [assessment bank and frozen predictions](../scripts/graph_release/causal_assess.py#L393) stayed byte-equivalent, while the log predictive score changed from −0.76005 to −247.13744. The separate full-training decision changed, as expected. Reserve inferential statements for the independent assessment.
* In a separate two-output control with three nonuniform grids, serial and nonlinear filters, a product and output modulation, the 8-substep RK4 result differed from independent interval-by-interval DOP853 by at most 2.45e−10 normalized. All 11 parameter tangents agreed with centered differences within 4.93e−11 in absolute units for both forcing conventions. This supports the tested smooth calculations only.
* Six synthetic exports reproduced byte-for-byte in fresh directories with Python hash seeds 1 and 992. The active implementation digest was `349e30d172d0f3822682ac048c5c589f045436dbd090ce5fab97ccd37b60edc2`. Versions were Python 3.12.16, NumPy 2.3.5, SciPy 1.16.3 and CasADi 3.7.2, with one BLAS thread. Cross-platform byte identity remains untested.

## Reproduce the counterexamples

Run this block in the repository at the pinned release with its environment active. It writes only synthetic checkpoints under `output/orion-release-probes-v1`. Running it again resumes the same plans. The printed labels describe the release under audit. Use a fresh root if the implementation changes.

```bash
export PYTHONPATH=src:.
export OPENBLAS_NUM_THREADS=1 VECLIB_MAXIMUM_THREADS=1 OMP_NUM_THREADS=1
python - <<'PY'
from pathlib import Path

import numpy as np
from scipy.linalg import expm

from autoformalism.research.integrated_forecast import inputs
from scripts.graph_release import flow_search, pipeline

root = Path("output/orion-release-probes-v1")


def event(i, t, x, y):
    """Make one synthetic training event."""
    return {
        "trajectory_id": f"train_{i:03}",
        "time": t.tolist(),
        "inputs": {k: v.tolist() for k, v in x.items()},
        "targets": {k: v.tolist() for k, v in y.items()},
        "auxiliaries": {},
        "covariates": {},
    }


def run(key, rows, clauses):
    """Issue one checkpointed training decision."""
    names = ", ".join(rows[0]["targets"])
    prompt = f"Predict {names}. Use measured initial values. {clauses}"
    result = pipeline.fit(root / key, prompt, rows)
    print(key, result["engine"], result["route"], result["reason"])
    return result


def replay(m, e):
    """Expose only initial readings and the supplied design."""
    return pipeline.predict(m, [e])[0]


t = np.linspace(0, 1, 17)
rows = []
for i in range(6):
    u, v = (-1) ** i * np.sin((i + 2) * t), np.cos((i + 1) * t) - 1
    rows.append(event(i, t, {"u": u, "v": v}, {"a": 1 + u + v, "b": 2 + v}))
m = run(
    "cancel",
    rows,
    "u must affect a. v must affect a. a must affect b. u must affect b.",
)
e = inputs(rows[0])
x = replay(m, e)
u = e["inputs"]["u"].copy()
u[5:10] = [1.0] * 5
z = replay(m, e | {"inputs": e["inputs"] | {"u": u}})
print("maximum changes", {k: max(abs(np.array(x[k]) - z[k])) for k in x})

t = np.linspace(0, 1, 33)
F = expm(np.array([[-2.9, 0.0, 1.0], [1.0, -3.1, 0.0], [0.0, 0.0, 0.0]]) / 32)
for scaled in (False, True):
    rows = []
    for i in range(6):
        u = np.sin((i + 2) * t) + 1.7 * scaled + 0.5 * (t >= 0.25) - 0.8 * (t >= 0.625)
        ab = [[0.2 + 0.04 * i, 0.3 - 0.03 * i]]
        for u0 in u[:-1]:
            ab.append((F @ np.r_[ab[-1], u0])[:2])
        a, b = np.asarray(ab).T
        rows.append(event(i, t, {"u": u}, {"a": a, "b": b * (1e12 if scaled else 1)}))
    common = "u must affect a. a must affect b. "
    if scaled:
        m = run(
            "sign",
            rows,
            common + "b must stay nonnegative. "
            "Error bound for a = .0001. Error bound for b = 1e8.",
        )
        e = inputs(rows[0])
        z = replay(
            m, e | {"initial": {"a": -1e-10, "b": 0.0}, "inputs": {"u": [0.0] * len(t)}}
        )
        print("minimum b", min(z["b"]))
        pair = pipeline.predict(m, [e, e | {"time": (3 * t).tolist()}])
        print("batch difference", max(abs(np.array(pair[0]["b"]) - replay(m, e)["b"])))
    else:
        m = run(
            "hidden",
            rows,
            common + "u must affect b through a hidden state. "
            "Error bound for a = .0001. Error bound for b = .0001.",
        )
        model = m["choice"]["model"]
        graph = flow_search.graph(model["equations"])
        print("unobserved states", graph.states - set(model["contract"]["targets"]))

t = np.linspace(0, 1, 9)
rows = []
for i in range(6):
    u = np.resize([1.0, -2.0], len(t)) * (1 + i)
    rows.append(event(i, t, {"u": u}, {"y": u * u - 0.001}))
m = run(
    "crossing",
    rows,
    "y must be positive. u must affect y. Error bound for y = .000001.",
)
e = inputs(rows[0])
print("observed-grid minimum", min(replay(m, e)["y"]))
try:
    replay(
        m,
        e
        | {
            "time": np.insert(t, 1, 1 / 24).tolist(),
            "inputs": {"u": np.insert(e["inputs"]["u"], 1, 0.0).tolist()},
        },
    )
except ValueError as err:
    print("same forcing at an extra knot", err)

t = np.arange(3, dtype=float)
for i, level in enumerate([10000.0, 10000.000000000004]):
    rows = [event(j, t, {"u": j * t}, {"y": np.full_like(t, level)}) for j in range(12)]
    m = run(f"numeric{i}", rows, "u cannot affect y. Gaussian SD for y = 1e-12.")
    s = m["inference"]["statements"]["y/forbidden_u"]
    print(s["scientific_disposition"], s["open_family_tests"]["forbidden"])

t = np.array([0.0, 1.0])
rows = [
    event(i, t, {"u": t}, {"y": 10.0 + v * t}) for i, v in enumerate([0.0, 0.0, 1.8])
]
run("bounded", rows, "u must affect y. Error bound for y = 1.")
PY
```
