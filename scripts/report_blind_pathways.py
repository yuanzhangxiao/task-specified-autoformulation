"""Apply disputed clauses to frozen fits and score changes after blind construction."""

from __future__ import annotations

import argparse
import base64
import io
import json
from collections import Counter
from html import escape
from pathlib import Path

import numpy as np
from matplotlib.figure import Figure

from autoformalism.rebuttal.prefit_replay import sealed_read, sealed_write
from autoformalism.research.pathway_specification import audit_probe, revise
from scripts import audit_specification_decisions as prior
from scripts import review_interpreted_routes as labels
from scripts import run_blind_pathways as routes
from scripts import run_blind_transfer as storage

ROOT = Path("output/phase-c-specification-revision-20261217")


def score(task: str, spec: dict, probes: list[dict]) -> list[dict]:
    """Flip each input rule, keeping the requested endpoint fixed when specified."""
    flipped = {
        u: {"required": "forbidden", "forbidden": "required"}[rule]
        for u, rule in spec["inputs"].items()
    }
    # Extract the disputed atom. Do not pass a second copy of the original
    # mechanism as a constraint alongside its counterfactual prohibition.
    endpoints = {}
    for key, rule in spec.items():
        if not key.startswith("m") or rule["driver"] not in flipped:
            continue
        if endpoints.setdefault(rule["driver"], rule["endpoint"]) != rule["endpoint"]:
            raise ValueError("Score each distinct named endpoint separately")
    decisions = revise(flipped, probes, endpoints)
    unchanged = revise(spec["inputs"], probes, endpoints)
    result = []
    for row, control in zip(decisions, unchanged, strict=True):
        reference = control["original"]
        proposed = row["if_forced_to_choose"]
        result.append(
            row
            | {
                "task": task,
                "reference": reference,
                "unperturbed_action": control["action"],
                "agreement": None if proposed is None else proposed == reference,
            }
        )
    return result


def direction_control(item: dict) -> bool:
    """Score exclusions of uniform response directions in the synthetic controls."""
    truth = item["truth"]
    actual = set(item["decision"]["revise_direction"])
    if item["expected"] in {"omit", "abstain"}:
        return not actual
    if truth["form"] == "both":
        # Instantaneous kernel sign is sign(b), integrated sign is
        # sign(b+c/pole) = -sign(b) for this particular generating family.
        return actual == {"nondecreasing", "nonincreasing"}
    gain = truth["b"] + truth["c"] / truth["pole"]
    return actual == ({"nonincreasing"} if gain > 0 else {"nondecreasing"})


def public_audit(root: Path) -> dict:
    """Read the reference only after verifying the model and decision identities."""
    saved = sealed_read(root / "review.json")
    frozen = sealed_read(root / "frozen.json")
    if saved["frozen"] != frozen["artifact_sha256"]:
        raise ValueError("Review and fits differ")
    decisions, probes = [], {}
    for name, public in saved["public"].items():
        branch = routes.read_branch(root, frozen, public["key"])
        probes[name] = [
            audit_probe(e, branch["names"], public["names"]) for e in branch["entries"]
        ]
        spec = labels.audit_reply(routes.base.PUBLIC / name, {})["expected"]
        decisions.extend(score(name, spec, public["entries"]))
    counts = Counter((d["confidence"], d["agreement"]) for d in decisions)
    with_endpoint = [d for d in decisions if d["endpoint"]]
    return {
        "review": saved["artifact_sha256"],
        "totals": saved["totals"],
        "order": {
            k: [
                sum(
                    direction_control(v)
                    for v in saved["controls"]
                    if v["expected"] == k
                ),
                total,
            ]
            for k, (_, total) in saved["totals"]["controls"].items()
        },
        "counts": {
            c: [counts[c, True], counts[c, False], counts[c, None]]
            for c in ("conditional_deduction", "numerical_support", "unresolved")
        },
        "explicit_endpoints": [
            sum(d["agreement"] is True for d in with_endpoint),
            len(with_endpoint),
        ],
        "packets": len({v["key"] for v in saved["public"].values()}),
        "revisions": decisions,
        "probes": probes,
    }


def transfer_audit(root: Path) -> tuple[dict, dict]:
    """Review both opposed transfer claims, preserving the reason for abstention."""
    review = sealed_read(root / "review.json")
    decisions = sealed_read(root / "decisions.json")
    if review["lock"] != decisions["artifact_sha256"]:
        raise ValueError("Unverified transfer decision")
    summary, raw = {}, {}
    for name, item in review["tasks"].items():
        c = decisions["cases"][item["case"]]
        raw[name] = c
        models = {}
        for arm in storage.experiment.ARMS:
            record = c["refit"][arm]
            i = record["winner"]
            models[arm] = (
                None
                if i is None
                else {
                    "equations": record["pool"][i]["formula"]["equations"],
                    "parameters": record["fits"][i]["fit"]["parameters"],
                }
            )
        rejected = (
            c["bound"]["exceeding_events"][str(storage.experiment.ALLOWANCES[0])] > 0
        )
        summary[name] = item | {
            "challenged": "isolated" if item["label"] == "linked" else "linked",
            "local_balance_contradicted": rejected,
            "models": models,
            **{k: c[k] for k in ("nmse", "basis", "wins", "bound")},
        }
    return {"review": review["artifact_sha256"], "panels": summary}, raw


def _table(header, rows):
    def line(values, tag):
        return (
            "<tr>"
            + "".join(f"<{tag}>{escape(str(v))}</{tag}>" for v in values)
            + "</tr>"
        )

    return (
        "<table>"
        + line(header, "th")
        + "".join(line(r, "td") for r in rows)
        + "</table>"
    )


def _detail(label, obj):
    body = escape(json.dumps(obj, indent=2))
    return f"<details><summary>{escape(label)}</summary><pre>{body}</pre></details>"


def _figure(standard, diverse):
    """Plot the largest omitted-event change beside an isolated control."""
    _, name, idx = max(
        (x["linked"]["forecast"]["nmse"] - y["linked"]["forecast"]["nmse"], name, i)
        for name, case in standard.items()
        for i, (x, y) in enumerate(
            zip(case["folds"], diverse[name]["folds"], strict=True)
        )
    )
    event = standard[name]["folds"][idx]["omitted"]
    fig = Figure(figsize=(10, 3.65), layout="constrained")
    for ax, arm in zip(fig.subplots(1, 2), ("linked", "isolated"), strict=True):
        case = (
            name
            if arm == "linked"
            else min(
                (n for n, c in diverse.items() if c["decision"] == "isolated"),
                key=lambda n: diverse[n]["nmse"]["isolated"],
            )
        )
        for label, data, kind, color, ls in [
            ("Local inflow only", standard, "isolated", "#aa4615", "--"),
            ("Transfer, first ranking", standard, "linked", "#704caf", "-."),
            ("Transfer, diverse shortlist", diverse, "linked", "#047e81", "-"),
        ]:
            row = next(f for f in data[case]["folds"] if f["omitted"] == event)
            curve = row[kind]["forecast"]["curves"][0]
            ax.plot(
                curve["time"],
                curve["predicted"]["y"],
                ls,
                color=color,
                lw=2,
                label=label,
            )
        ax.scatter(
            curve["time"][::6],
            curve["observed"]["y"][::6],
            s=12,
            facecolors="white",
            edgecolors="#11233c",
            label="Observed",
            zorder=5,
        )
        ax.set_title(f"{arm.capitalize()} · {event}", loc="left")
        ax.set_xlabel("Time on the supplied grid")
        ax.grid(alpha=0.2)
        ax.spines[["right", "top"]].set_visible(False)
        if arm == "linked":
            ax.set_ylabel("Measured store depth (m)")
        else:
            ax.legend(fontsize=8)
    return _encode(fig)


def _encode(fig: Figure) -> str:
    buf = io.BytesIO()
    fig.savefig(buf, format="png", dpi=145)
    return base64.b64encode(buf.getvalue()).decode()


def illustration(result: dict) -> str:
    """Display one named example after the blind experiment has finished."""
    task = "phase_c_dalla_man_t2_canonical_named_hard_rates_v1"
    (probe,) = (
        row
        for row in result["probes"][task]
        if row["input"] == "insulin_pmol_per_kg_min" and row["target"] == "I"
    )
    witness = probe["evidence"]["excluded"]["independent"]
    events = routes.base.events(routes.base.PUBLIC / task, "train")
    by_id = {e["trajectory_id"]: e for e in events}
    a, b = (by_id[key] for key in witness["events"])
    observed = np.subtract(b["targets"]["I"], a["targets"]["I"])
    t = np.asarray(a["time"])
    if (
        not np.array_equal(t, b["time"])
        or observed[t == witness["time"]].item() != witness["difference"]
    ):
        raise ValueError("Example no longer matches the frozen pair")
    fig = Figure(figsize=(10, 3.65), layout="constrained")
    ax = fig.subplots()
    ax.plot(t, observed, color="#142b42", linewidth=2.6, label="Observed")
    rows = []
    for form, color in zip(
        routes.study.FORMS, ["#767a80", "#ba4e16", "#0b827c", "#724ab0"], strict=True
    ):

        def simulate(event, vector=probe["vectors"][form]):
            return routes.study.predict(
                vector,
                probe["signal_order"][1:],
                t,
                event["targets"]["I"][0],
                event["inputs"] | event["auxiliaries"],
            )

        delta = simulate(b) - simulate(a)
        gap = delta[t == witness["time"]].item()
        (check,) = (w for w in probe["contrasts"][form] if w["claim"] == "independent")
        if not np.isclose(gap, check["predicted"]):
            raise ValueError("Illustrated vector differs")
        ax.plot(t, delta, color=color, ls="--", label=form.capitalize())
        rows.append((form, f"{probe['scores'][form]:.6f}", f"{gap:+.2f}"))
    ax.axvline(witness["time"], lw=1, ls=":", color="black")
    ax.scatter(witness["time"], witness["difference"], color="#142b42", zorder=5)
    ax.set_title("T2-hard · insulin difference · train_015 minus train_003", loc="left")
    ax.set_ylabel("Insulin difference (pmol/L)")
    ax.set_xlabel("Time (min)")
    ax.spines[["right", "top"]].set_visible(False)
    ax.grid(alpha=0.18)
    ax.legend(ncol=2, fontsize=9)
    return (
        f'<img alt="Insulin difference" src="data:image/png;base64,{_encode(fig)}">'
        + _table(
            [
                "Input enters",
                "Omitted-event NMSE",
                "Minute 44, all-training fit (pmol/L)",
            ],
            rows,
        )
    )


def html(result, plot):
    grid, refined = result["grid"], result["refined"]
    panels = result["ranked"]["panels"]
    alternate = result["diverse"]["panels"]

    def metrics(d):
        items = [
            p
            for entries in d["probes"].values()
            for p in entries
            if "independent" in p["evidence"]["excluded"]
        ]
        return (
            len(items),
            sum(bool(e["decision"]["preferred"]) for e in items),
            sum(bool(e["supported_contrasts"]) for e in items),
        )

    def ratio(pair):
        return "/".join(map(str, pair))

    parts = [
        """<!doctype html><html lang="en"><meta charset="utf-8">
    <meta name="viewport" content="width=device-width, initial-scale=1">
    <title>When should the model specification change?</title>
    <style>
    body{margin:auto;max-width:1000px;padding:24px;
    font:17px/1.6 system-ui;color:#152e44}
    h1,h2{line-height:1.2;letter-spacing:-.03em}h2{margin-top:2em}
    th,td{text-align:left;vertical-align:top;padding:8px;
    border-bottom:1px solid #ccdbdf}
    th{background:#edf4f4}table{width:100%;border-collapse:collapse;font-size:.9em}
    p,li{max-width:84ch}
    pre{white-space:pre-wrap;background:#f3f6f6;padding:1rem;font-size:14px}
    details,div{overflow-wrap:anywhere}
    summary{cursor:pointer;color:#076b68;padding:6px 0}
    small,a{color:#096967}img{max-width:100%}section{overflow-x:auto}
    aside{padding:14px 20px;border-left:4px solid #068477;background:#f2f8f8}
    @media(max-width:720px){body{padding:12px}table{font-size:.8em}}
    </style><body><small>PHASE C　/　17 DEC 2026　/　TRAINING EVENTS ONLY</small>
    <h1>When should the model specification change?</h1>
    <aside>Amend a requirement if it contradicts the observations under
    stated assumptions. Keep a better-fitting explanation as an alternative. Check the
    proposed equations against the very discrepancy that prompted the change.</aside>
    <h2>1　The original 19 input questions</h2>
    <p>Each input was challenged five ways. The same three CSTR-hard inputs
    supplied the decisive evidence in every row. Confidence describes the kind of
    evidence, without assigning a probability.</p><section>""",
        _table(
            [
                "Reading",
                "Conclusion on the three decided cases",
                "Decided",
                "Deferred",
                "Reference agreement",
            ],
            (
                (
                    k.replace("_", " "),
                    prior.REFERENCE[k][0],
                    d["decided"],
                    d["abstentions"],
                    "Reference silent"
                    if d["reference_silent"]
                    else ratio((d["agreement"], d["decided"])),
                )
                for k in prior.REFERENCE
                for d in [result["prior"][k]]
            ),
        ),
        """</section><p>At time 9.7 on train_001 and train_002,
    forbidding the effect of Cf
    forced equal forecasts for 376.958 and 354.154 K. One error would reach at least
    11.402 K, beyond the 0.062 K allowance. At time 25 the inputs matched again but
    the temperatures still differed by 22.58 K. The response must be able to retain
    history. A measured state can do this. The reference only requires a response.</p>
    <p><a href="../specification-decisions-20261217/REPORT.md">Six contradictions</a>
    · <a href="../specification-decisions-20261217/audit.json">All 95 decisions</a></p>
    <h2>2　From scratch, is an input allowed to matter?</h2>""",
        f"""<p>The solver received channel roles and training observations.
    It constructed four
    competing explanations for each of 72 input-output pairs on 28 public variants
    ({grid["packets"]} distinct masked training packets). We froze its decisions before
    consulting the reviewed specifications. We inverted each of 48 input requirements
    and also checked the unaltered requirements. A named endpoint took precedence over
    generic input use. An unmentioned connection carries no negative label.
    All deductions assume a deterministic system, shared causal preparation,
    accurate supplied histories and the stated observation tolerance.
    Different hidden initials could break the argument.</p>""",
        _table(
            [
                "Fit",
                "Conditional agreement",
                "Numerical agreement if acted on",
                "Deferred even with suggestions",
                "Named endpoints, including suggestions",
            ],
            (
                (
                    name,
                    ratio(
                        (
                            d["counts"]["conditional_deduction"][0],
                            sum(d["counts"]["conditional_deduction"]),
                        )
                    ),
                    ratio(
                        (
                            d["counts"]["numerical_support"][0],
                            sum(d["counts"]["numerical_support"]),
                        )
                    ),
                    d["counts"]["unresolved"][2],
                    ratio(d["explicit_endpoints"]),
                )
                for name, d in (("Rate grid", grid), ("Continuous refinement", refined))
            ),
        ),
        """<p>With only contradictions allowed to change a clause, 16 bans were amended,
    32 decisions deferred, and no unaltered input requirement changed. This study is
    imbalanced. The reference requires 46 inputs and forbids just two. Always requiring
    a response would agree 46 times without detecting a single irrelevant input.</p>
    <p>For each driver u and output y we fitted the following response model, using
    supplied signals x and observed initial y. Each input was allowed to enter neither
    equation, the first, the second, or both. Other signals were free in both.</p>
    <aside>dy/dt = a - p y + b·x + z<br>
    dz/dt = c₀ - q z + c·x,　z(0) = 0,　p,q &gt; 0</aside>
    <p>A direct term in dy/dt can still carry history through y. Multiple internal
    mechanisms can realize the same forecast. Each pair is fitted independently.
    Combining several proposed clauses requires a joint fit.</p>""",
        _table(
            [
                "Fit",
                "Pairs contradicting independence",
                "With numerical choice",
                "Choice reproduces all recorded differences",
            ],
            (
                (name, *metrics(d))
                for name, d in (("Rate grid", grid), ("Continuous refinement", refined))
            ),
        ),
        """<p>Each difference must have the observed sign and an error no greater than
    twice the point tolerance (1% of pooled training SD per observation).
    This tests each all-training fit separately from forecast error. A missing
    response can be diagnosed even if the proposed replacement fails.</p>
    <p>In T2-hard the infusion and control differ by +15.992 pmol/L of insulin
    at minute 44 and -3.796 at minute 112. Neither uniform direction explains both
    under a shared start. The infusion varies in only one event, so its specific
    route remains open. In T2-easy other supplied signals also change.</p>
    <p>The four average errors look almost identical. Each curve below
    uses a vector fitted on all training events. The NMSE column instead
    uses whole-event omissions. The lowest mean error conceals the largest
    error on the measured intervention at minute 44.</p>""",
        illustration(refined),
        "<h2>3　Controls with known equations</h2>",
        _table(
            [
                "True role",
                "Excluded directions correct",
                "Grid role",
                "Continuous role",
            ],
            (
                (
                    k,
                    ratio(grid["order"][k]),
                    ratio(pair),
                    ratio(refined["totals"]["controls"][k]),
                )
                for k, pair in grid["totals"]["controls"].items()
            ),
        ),
        """<p>A monotone system should rule out only the opposite direction.
    A system whose impulse response changes sign can rule out both. An
    uninformative or confounded input should trigger neither exclusion.</p>
    <p>These are noiseless, in-family controls. Each of eight seeds had three
    generating forms, plus a case with identical input histories. Two events
    share an active schedule while varying the irrelevant input. Folds therefore
    test new combinations of familiar schedules. Refinement was added
    after observing coarse-grid errors and remains exploratory.</p>
    <h2>4　Does a second store supply the measured one?</h2>
    <p>A manual adapter labeled the survey roles. Each panel went to the same
    two-store constructor without a connectivity label. We tested the opposite transfer
    rule after the fits were locked. Under local inflow only and nonnegative
    discharge the level cannot exceed its initial value plus cumulative local input
    divided by area. Violations require another source under those assumptions.</p>
    <section>""",
        _table(
            [
                "Public panel",
                "Events above ceiling",
                "Local NMSE",
                "Transfer NMSE, first",
                "Transfer NMSE, diverse",
                "First → diverse",
            ],
            (
                (
                    k.removeprefix("phase_c_detention_")
                    .removesuffix("_v1")
                    .replace("_", " "),
                    f"{p['bound']['exceeding_events']['0.01']}/6",
                    f"{p['nmse']['isolated']:.5g}",
                    f"{p['nmse']['linked']:.5g}",
                    f"{alternate[k]['nmse']['linked']:.5g}",
                    p["decision"] + " → " + alternate[k]["decision"],
                )
                for k, p in panels.items()
            ),
        ),
        f"""</section><p>All numbers use forecasts of whole omitted training events.
    The four panels share six schedules. The exploratory shortlist preserved
    different outlet laws at the same budget after seeing the first failure.</p>
    <img alt="Omitted training forecasts" src="data:image/png;base64,{plot}">
    <p>In the coupled case the first six models used the same measured outlet
    exponent on this fold. Including different exponents allowed the transfer
    model to track the peak. In the isolated case the simpler equation is
    preferred numerically. Small transfers could remain undetectable.</p>""",
    ]
    for name, p in alternate.items():
        parts.append(_detail(name + " · equations and ceiling evidence", p))
    parts.append("""<h2>5　Decision records</h2>
    <p>Each record keeps the challenged clause,
    proposed response, alternatives, initial conditions and measured contradictions.
    The first coefficient in each vector multiplies 1. Both the grid and
    refined records are in <a href="summary.json">summary.json</a>. The
    fold vectors are retained in the corresponding sealed fit files.</p>""")
    for task, probes in refined["probes"].items():
        parts.append(
            _detail(
                task + " · continuous fit",
                {
                    "clauses": [d for d in refined["revisions"] if d["task"] == task],
                    "probes": probes,
                },
            )
        )
    return "".join(parts) + "</body></html>"


def report(root: Path):
    """Rebuild a review from sealed training runs without launching a fit."""

    def path(stem, suffix):
        return stem.with_name(stem.name + "-" + suffix)

    old = sealed_read(prior.OUTPUT / "audit.json")
    ranked, first = transfer_audit(path(storage.ROOT, "ranked"))
    diverse, second = transfer_audit(path(storage.ROOT, "diverse"))
    result = sealed_write(
        root / "summary.json",
        {
            "prior": old["by_type"],
            "prior_review": old["artifact_sha256"],
            "ranked": ranked,
            "diverse": diverse,
            **{k: public_audit(path(routes.ROOT, k)) for k in ("grid", "refined")},
        },
    )
    (root / "REPORT.html").write_text(html(result, _figure(first, second)))
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=ROOT)
    args = parser.parse_args()
    result = report(args.root)
    print({k: result[k]["counts"] for k in ("grid", "refined")})
