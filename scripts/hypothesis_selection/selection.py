"""Lock all decisions without loading forecast requests or omitted observations."""

from __future__ import annotations

from dataclasses import asdict
from pathlib import Path

from scripts.feedback_paths import audit, behavior, graph, issue, trials
from scripts.feedback_paths.public import Brief
from scripts.formal_evaluation import identity as ids
from scripts.graph_release import locks

from . import campaign, episodes, evidence, policy

FITS = "f0ab5f7c147ae72fae45b82be28bf8c22bdf64b31515ec4dcf07278609f7a9fd"
PUBLIC = "8ed49a3240659de8e4dfdc941db82f9ed4c27278209ae9cefb22eadcfc2e7a6b"
ARMS = issue.POLICIES
RULES = policy.RULES


def plan(interpreted: str) -> dict:
    return {
        "document": ids.sha(campaign.PLAN),
        "training": FITS,
        "public": PUBLIC,
        "readings": interpreted,
        "parents": audit.PARENT_SIGNS,
        "sources": {
            f.name: ids.sha(f)
            for f in (
                Path(__file__),
                *(
                    Path(m.__file__)
                    for m in (policy, episodes, evidence, audit, behavior, issue)
                ),
            )
        },
    }


def examine(
    previous: list[dict],
    claims: list[dict],
    key: str,
    loss: float,
    profile: audit.Profile,
    model: graph.Model | None,
    point: list[float],
    safe: set[str],
    responses: list[dict],
) -> policy.Candidate:
    grades = [
        evidence.classify(c, profile, model, point, safe, responses) for c in claims
    ]
    original = [evidence.annotate(c, profile.test(c)) for c in previous]
    return policy.Candidate(
        key,
        loss,
        model.cost if model else (),
        policy.signature(profile, grades),
        tuple(grades),
        tuple(original),
    )


def compare(info: dict, models: dict[str, policy.Candidate], incomplete: bool) -> dict:
    """Each choice sees only its own eligible roster and the common parent."""
    portfolios = {}
    selected = {k: {} for k in RULES}
    for arm in ARMS:
        before = info["selected"][arm]
        roster = info["rosters"][arm]
        expected = [k for k in roster if k in models]
        if (
            len(roster) != 20
            or len(set(roster)) != 20
            or expected != before["qualified"]
            or ("parent" in models) != (info["parent_loss"] is not None)
            or "parent" in roster
        ):
            raise ValueError("Changed fitting opportunities")
        pool = [models[k] for k in expected]
        if "parent" in models:
            pool.append(models["parent"])
        portfolios[arm] = policy.portfolio(pool)
        for rule in RULES:
            rec = policy.choose(pool, rule)
            selected[rule][arm] = rec | {
                "changed": rec["key"] != before["key"],
                "common_checks_complete": rec["common"] == "supported"
                and not incomplete,
            }
        base = selected["original"][arm]
        if (
            base["changed"]
            or base["loss"] != before["loss"]
            or base["band"] != sorted(before["band"])
        ):
            raise ValueError("Original selector changed")
    return {"selected": selected, "portfolios": portfolios}


def select_one(
    study: trials.Study,
    key: str,
    brief: Brief,
    info: dict,
    trials_by_key: dict,
    parent: dict | None,
    previous: list[dict],
    interpretation: dict,
) -> dict:
    """Reuse immutable evidence. Re-simulate only when a behavioral claim is made."""
    claims = interpretation["claims"]
    probe = any(c["kind"] == "adaptation" for c in claims)
    train, _, series = study.training(key, brief, info["parent"])
    if train.info != info["settings"] or info["key"] != key:
        raise ValueError("Different fitting data or scales")
    rows = series["rows"]
    models = {}
    if info["parent_loss"] is not None:
        if parent is None or info["parent"] != parent["parent"]:
            raise ValueError("Missing parent evidence")
        checks = episodes.inspect(brief, rows, series["predicted"]) if probe else []
        models["parent"] = examine(
            previous,
            claims,
            "parent",
            info["parent_loss"],
            audit.Profile.parent(brief, parent),
            None,
            [],
            set(),
            checks,
        )
    count = 0
    for name, trace in sorted(trials_by_key.items()):
        result = trace["result"]
        if result["issues"]:
            continue
        model = graph.restore(brief, trace["option"]["model"])
        profile = audit.Profile.revised(brief, trace)
        checks = episodes.replay(brief, train, rows, model, result) if probe else []
        count += int(probe)
        models[name] = examine(
            previous,
            claims,
            name,
            result["loss"],
            profile,
            model,
            result["theta"],
            evidence.nonnegative(brief, model, rows),
            checks,
        )
    return {
        "key": key,
        "training": info[ids.DIGEST],
        "reading": interpretation,
        "earlier": previous,
        "behavior_replays": count,
        "models": {k: asdict(v) for k, v in models.items()},
        **compare(
            info, models, bool(interpretation["uncovered"] or interpretation["missing"])
        ),
    }


def select(
    study: trials.Study, out: Path, interpreted: str, verify: bool = False
) -> str:
    """Checkpoint each assignment independently. A verification recomputes all."""
    ledger = issue.frozen(study, FITS)
    _, briefs, parents = study.load()
    previous = ids.read(study.folder / "proposals.json", ledger["offers"])["claims"]
    audit_book = ids.read(study.replay / "edges.json", audit.PARENT_SIGNS)
    if campaign.collect(out, briefs, PUBLIC) != interpreted:
        raise ValueError("Changed public replies")
    book = ids.read(out / "readings.json", interpreted)["consensus"]
    root = out / "selected"
    tag = ids.write(root / "plan.json", plan(interpreted))[ids.DIGEST]
    tickets = {}
    for key, training in sorted(ledger["tasks"].items(), reverse=verify):
        code = key.split("/")[0]
        path = root / key / "selection.json"
        with trials._lock(path.parent):
            info, records = issue.read_trials(study.folder / "fits" / key, training)
            if (
                info["parent"] != parents[key]["parent"]
                or info["offers"] != ledger["offers"]
            ):
                raise ValueError("Different parent or graph proposals")
            if path.exists() and not verify:
                rec = trials.sealed_read(path)
                if (
                    rec["plan"] != tag
                    or rec["key"] != key
                    or rec["training"] != training
                ):
                    raise ValueError("Different decision checkpoint")
            else:
                detail = select_one(
                    study,
                    key,
                    briefs[code],
                    info,
                    records,
                    audit_book["tasks"].get(key),
                    previous[code],
                    book[code],
                )
                rec = ids.write(path, locks.plain({"plan": tag, **detail}))
            tickets[key] = rec[ids.DIGEST]
    return ids.write(root / "manifest.json", {"plan": tag, "tasks": tickets})[
        ids.DIGEST
    ]


def decision_book(study: trials.Study, out: Path, selection: str) -> dict:
    """Check the entire choice ledger before making the first forecast."""
    old = issue.frozen(study, FITS)
    root = out / "selected"
    manifest = ids.read(root / "manifest.json", selection)
    cfg = ids.read(root / "plan.json", manifest["plan"])
    if (
        set(old["tasks"]) != set(manifest["tasks"])
        or ids.content_hash(plan(cfg["readings"])) != manifest["plan"]
        or ids.read(out / "readings.json", cfg["readings"])["plan"] != PUBLIC
    ):
        raise ValueError("Unrecognized decision plan")
    result = {}
    for key, digest in manifest["tasks"].items():
        s = ids.read(root / key / "selection.json", digest)
        if (
            s["plan"] != manifest["plan"]
            or s["key"] != key
            or s["training"] != old["tasks"][key]
            or set(s["selected"]) != set(RULES)
            or any(set(v) != set(ARMS) for v in s["selected"].values())
        ):
            raise ValueError("Missing or mismatched decisions")
        result[key] = s
    return result


if __name__ == "__main__":
    cli = trials.cli()
    cli.add_argument("out", type=Path)
    cli.add_argument("readings")
    cli.add_argument("--verify", action="store_true")
    a = cli.parse_args()
    print(
        select(trials.Study(a.pilot, a.replay, a.folder), a.out, a.readings, a.verify)
    )
