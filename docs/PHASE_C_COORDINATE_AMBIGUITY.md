# When changing an initial value reveals a hidden state

## A two-instrument control

Two instruments respond to the same applied drive \(u\). Each has a relay that drives an observed output \(y\). One has a fast relay, the other a slow relay. Their equations in physical time are

\[
\begin{array}{ll}
\dot z=u-a z, & \dot y=z-b y,\\
\dot w=u-b w, & \dot y=w-a y .
\end{array}
\]

Take \(a=2,\ b=0.5\). With both relays initially zero and \(y(0)=0\), **no drive can distinguish the two visible outputs**. Eliminating either relay gives
\[
\ddot y+(a+b)\dot y+ab y=u.
\]
The output and its initial slope agree. The relays differ by \(w=z+(a-b)y\). Consequently, the mathematical requirement that a relay transmit the drive can hold for both, even with different internal measurements.

Now change the observed initial value to \(h\), keeping both relay starts at zero. The difference between the two outputs is
\[
 y_{a,b}(t)-y_{b,a}(t)=h(e^{-bt}-e^{-at}).
\]
Its largest absolute value occurs at \(t=\log(a/b)/(a-b)\) for distinct positive rates and nonzero \(h\). At \(h=1\) the gap reaches 0.47247 near time 0.9242. This result holds for any common drive. With unknown shared relay starts one initial condition can be absorbed into a different start. Two distinct observed starts rule out that explanation.

## What the public pipeline found

The [example generator](../scripts/discovery_example.py) supplies five piecewise-linear commands, exact starts and shared parameters. The fit sees only the drive, output and one requirement, “The drive must affect the output through the internal relay.” The cited reading separates the path from the relay’s physical identity. The two extra sensor packets represent alternative possible instruments. They are opened separately after fitting.

The ordinary search used 40 starts and retained its first decision. It supported a route through an intermediate and left the material identity open. It found an approximate nonlinear model. Neither reference equation was supplied. With \(s=t/0.2,\ Y=y/0.878786,\ U=u\), the fitted equations rounded for display are

\[
\begin{aligned}
r&=0.100030\, \frac{Y}{0.005+|Y|}\,Z,\\
dY/ds &=r-0.401375Y+0.00046227,\\
dZ/ds &=-r+0.455036U,\qquad Z(0)=0.0254695.
\end{aligned}
\]

The fitted coordinate tracks the slow relay more closely. The search cannot infer which instrument generated the only visible output.

| Evaluation of the same fixed fit | Fast relay first | Slow relay first |
|---|---:|---:|
| Training output NMSE | 0.00003448 | 0.00003448 |
| New ramp from output 0 | 0.00001176 | 0.00001176 |
| Same ramp from output 1 | **0.5923** | **0.00001839** |
| Relay sensor NMSE, calibration on the other commands | 0.2581 | 0.00003501 |

The sensor comparison holds out one command group at a time for calibration. The underlying dynamics used all five observed training outputs. The two ramps are synthetic follow-up queries. They were scored on post-start output errors divided by the observed training variance after the fit was fixed. These are separate from the nine-system comparison. The interactive report uses a step command to illustrate the same identity.

## What the algorithm can determine generally

Let \(y\in\mathbb R^p\) be the vector of observed target states, and \(z\) the hidden states. Consider a fixed change of coordinates \(W=A z+B y+c\) with \(A\) invertible, leaving \(y\) untouched. Assume that both representations must preserve a common hidden initial value across events. Stack the observed initial differences \(y_j(0)-y_1(0)\) as rows of \(D\). Then
\[
 W_j(0)=W_1(0)\quad\text{for every }j
 \quad\Longleftrightarrow\quad D B^\top=0 .
\]

**Proof.** Subtraction cancels the shared initial hidden vector and the constant offset. This leaves \(B(y_j(0)-y_1(0))\) for every event. Each row of \(B\) must therefore belong to the null space of \(D\). This is an equivalence for preparation alone. Other scientific or dynamical conditions may exclude more transformations.

**Minimum additional starts.** Write \(r=\operatorname{rank}(D)\). Each new initial vector adds at most one independent row, so at least \(p-r\) more are necessary for full rank. If independent resets are feasible, start from the reference preparation and vary one nonpivot coordinate at a time, leaving every other start fixed. Each change adds its own independent direction modulo the existing rows. The \(p-r\) starts are sufficient. This optimality applies only to eliminating affine mixing with the measured targets.

The [implementation](../scripts/model_discovery/preparation.py) returns independent witness events, a basis for the permitted mixing and the individual targets that can close the rank gap. Row reduction costs \(O(np^2)\) arithmetic operations for \(n\) events. Exact rational arithmetic treats recorded starts as exact. Bit costs depend on the values. Very small independent differences count under this assumption. Neither noise robustness nor practical feasibility follows.

**Effect on the sensor analysis.** With full rank, \(B=0\). With one hidden state remaining, an invertible affine change is simply \(W=\alpha z+c\) with \(\alpha\ne0\). Composing this with any monotone measurement preserves order up to reversal. The lower of the increasing and decreasing [error bounds](PHASE_C_SENSOR_ORDER.md) therefore applies to every such representation. A pure positive gain with no offset is a narrower assumption and its bound need not survive a shift.

In both searches all six linked final sensors had a single hidden state and three distinct starts of their one observed target. The 12 checks cover seven distinct fitted models. The oxygen discrepancy of at least 15.2743 units therefore also survives these coordinate changes. The statement is conditional on a fixed fit and common preparation. Numerical sensitivity uses the same transformed bands. Nonlinear changes such as \(W=z_0+(1+y^2)(z-z_0)\), other hidden states, direct dependence of the sensor on \(y\), and alternative fits can escape the argument.

## Reproduce on a clean checkout

Use a project environment with the fitting dependencies and jq. Run from the project root with Bash. The example needs no benchmark files, language model, account or network. Running the same commands again reuses saved checks and fits.

```bash
set -euo pipefail
source .venv/bin/activate
export PYTHONPATH="$PWD/src:$PWD"
d=output/demo-relay
q="$d/public"
python -m scripts.discovery_example "$q"
p="$q/$(jq -er .fit "$q/packets.json")"
discover_task() { python scripts/run_experiment.py discover "$@"; }

discover_task fit "$p" "$q/request.json" "$d/fit" | tee "$d/result.json"
pin=$(jq -er .artifact_sha256 "$d/result.json")
opinion=$(jq -er .interpretation "$d/result.json")
discover_task forecast "$p" "$d/fit" "$pin" "$q/schedules.json" "$d/new"
discover_task review "$p" "$d/fit" "$pin" "$opinion" > "$d/review.json"
jq .preparation "$d/review.json"
for label in fast slow; do
    other="$q/$(jq -er ".$label" "$q/packets.json")"
    discover_task sensors "$p" "$q/request.json" "$d/fit" "$pin" "$other" \
        "$q/measurement.json" "$d/$label" | tee "$d/$label.json"
    sensor_pin=$(jq -er .sensors "$d/$label.json")
    discover_task review "$p" "$d/fit" "$pin" "$opinion" \
        --audit "$d/$label" "$sensor_pin" > "$d/review-$label.json"
    jq '.strategies.revision.forecast.sensors.channels.relay.role.affine' "$d/review-$label.json"
done
```

The first review reports initial-difference rank zero. It recommends varying the observed output if feasible. Each sensor review retains this finding. With the same fit, the two sensor errors can differ by orders of magnitude. To verify an archived fit without new optimization, append `--verify` to its fit command.

The following optional evaluation reproduces the two synthetic forecast rows from the sealed forecasts. Keep it separate from fitting.

```bash
python - "$d" <<'PY'
import json
import sys
from pathlib import Path
import numpy as np
from scripts.discovery_example import simulate

root = Path(sys.argv[1])
def read(name):
    return json.loads((root / name).read_bytes())

q = read("public/schedules.json")
events = read(f"public/{q['packet']}/train.json")["value"]["rows"]
variance = np.var([e["targets"]["output"] for e in events])
out = read("new/forecasts.json")["responses"]
for item in q["batch"]:
    slot, s = item["slot"], item["schedule"]
    f = out[slot]["forecast"]
    assert f["selected"] == f["served"] and not f["issues"]
    y = np.array(f["curve"]["targets"]["output"])[1:]
    for a, b in [(2, 0.5), (0.5, 2)]:
        _, ref = simulate(np.array([s["inputs"]["drive"]]), a, b,
                          s["time"][1], s["initial"]["output"])
        print(slot, a, np.mean((y - ref[0, 1:])**2) / variance)
PY
```
