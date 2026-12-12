"""Fit a frozen, single-opportunity CPU router from real ASK/WAIT full-episode runs.

Pair by original instance; independent model samples need not share an exact prefix.
Development policy values below use the balanced assigned arms, never imputed rewards.
"""

import argparse
import hashlib
import json
import math
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from ctxmgr.harness.help_value import FEATURES, VERSION, assigned_fraction, policy_digest, predict  # noqa: E402
from help_report import inspect_episode, manifest  # noqa: E402


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def one_log(directory, name):
    paths = list(directory.rglob(name))
    if len(paths) != 1:
        raise ValueError(f"expected one {name} under {directory}, found {len(paths)}")
    return read(paths[0])


def collect(root, benchmark, actor, manager, budget):
    rows = []
    paired = defaultdict(set)
    for item in manifest(root):
        arm = {"mgr_fork_ask": "ASK", "mgr_fork_wait": "WAIT"}.get(item["condition"])
        if not arm or (
            item["benchmark"], item["actor"], item["manager"], int(item["budget"])
        ) != (benchmark, actor, manager, budget):
            continue
        unit = item["instance_id"]
        if arm in paired[unit]:
            raise ValueError(f"duplicate {arm} arm for {unit}")
        paired[unit].add(arm)
        directory = root / item["output"]
        audit = inspect_episode(root, item)
        if audit["status"] != "scored":
            raise ValueError(f"missing or mismatched official outcome in {directory}: {audit['status']}")
        group = f"cb-seed:{int(item['seed'])}" if benchmark == "cb" else f"bcp:{unit}"
        reward = audit["score"]
        total_pf = audit.get("total_nominal_pflops")
        manager_pf = audit.get("manager_nominal_pflops")
        if total_pf is None or manager_pf is None:
            raise ValueError(f"incomplete audited actor / manager compute in {directory}")
        native = directory / "harbor" / "trial" / "agent"
        whenhow = one_log(native, "whenhow.json")
        events = [e for e in whenhow["events"] if e["kind"] == "help_value_decision"]
        if len(events) > 1 or (events and events[0]["action"] != arm):
            raise ValueError(f"expected zero or one {arm} opportunity in {directory}")
        dispatch = [e for e in whenhow["events"] if e["kind"] == "help_value_edit"]
        if len(dispatch) != int(arm == "ASK" and bool(events)):
            raise ValueError(f"unexpected manager dispatch in {directory}")
        features = [float(events[0]["features"][key]) for key in FEATURES] if events else None
        if features is not None and not all(map(math.isfinite, features)):
            raise ValueError(f"nonfinite features in {directory}")
        rows.append({
            "unit": unit, "group": group, "arm": arm, "features": features,
            "threshold": events[0]["threshold_fraction"] if events else None,
            "prefix": events[0]["context_sha256"] if events else None,
            "reward": reward, "cost": total_pf, "manager_cost": manager_pf,
        })
    if not paired or any(arms != {"ASK", "WAIT"} for arms in paired.values()):
        raise ValueError("need a complete scored ASK and WAIT arm for every selected instance")
    thresholds = defaultdict(set)
    for row in rows:
        if row["features"] is not None:
            thresholds[row["unit"]].add(row["threshold"])
    if any(len(values) != 1 for values in thresholds.values()):
        raise ValueError("paired arms used different opportunity thresholds")
    return rows


def schedule_for(rows):
    eligible = [r for r in rows if r["features"] is not None]
    if not eligible:
        raise ValueError("no reached opportunities to verify the schedule")
    if all(r["threshold"] == assigned_fraction(r["unit"]) for r in eligible):
        return {"kind": "instance_hash_v1"}
    fractions = {r["threshold"] for r in eligible}
    if len(fractions) != 1 or not 0 < float(next(iter(fractions))) < 1:
        raise ValueError("expected preassigned hashed fractions or a single fixed override")
    return {"kind": "fixed", "fraction": next(iter(fractions))}


def verify_online_decision(out, item, model, n_sessions):
    whenhow = one_log(out / "harbor" / "trial" / "agent", "whenhow.json")
    decisions = [e for e in whenhow["events"] if e["kind"] == "help_value_decision"]
    if len(decisions) > 1 or whenhow["summary"].get("manager_mode") != "learned":
        raise ValueError(f"invalid learned-policy telemetry in {out}")
    if not decisions:
        if n_sessions:
            raise ValueError(f"editor dispatched before any opportunity in {out}")
        return
    event = decisions[0]
    schedule = model["opportunity_schedule"]
    fraction = (assigned_fraction(item["instance_id"]) if schedule["kind"] == "instance_hash_v1"
                else schedule["fraction"])
    x = [float(event["features"][key]) for key in FEATURES]
    action = "ASK" if predict(model["utility_difference_weights"], x) > 0 else "WAIT"
    if (event.get("mode") != "learned" or event.get("policy_sha256") != policy_digest(model)
            or event.get("threshold_fraction") != fraction or not all(map(math.isfinite, x))
            or event["action"] != action or n_sessions != int(action == "ASK")):
        raise ValueError(f"recorded action, dispatch, threshold or policy fingerprint differs in {out}")


def fit(rows, penalty, ridge):
    betas = {}
    for arm in ("ASK", "WAIT"):
        cells = [r for r in rows if r["arm"] == arm and r["features"] is not None]
        if not cells:
            raise ValueError(f"no reached training opportunities for {arm}")
        x = np.array([[1, *r["features"]] for r in cells])
        y = np.array([r["reward"] - penalty * r["cost"] for r in cells])
        regularizer = np.eye(x.shape[1]) * ridge
        regularizer[0, 0] = 0
        betas[arm] = np.linalg.solve(x.T @ x + regularizer, x.T @ y)
    return (betas["ASK"] - betas["WAIT"]).tolist()


def evaluate(rows, router, penalty):
    # Before the one decision every policy agrees, so unreached episodes have weight 1.
    # Each arm is assigned once per instance (propensity 1/2 after reaching the point).
    totals = dict(reward=0., total_pf=0., manager_pf=0., asked_fraction=0., utility=0.)
    for row in rows:
        x = row["features"]
        ask = x is not None and router(x)
        weight = 1 if x is None else 2 * int(ask == (row["arm"] == "ASK"))
        totals["reward"] += weight * row["reward"]
        totals["total_pf"] += weight * row["cost"]
        totals["manager_pf"] += weight * row["manager_cost"]
        totals["asked_fraction"] += int(ask)
    for key in totals:
        totals[key] /= len(rows)
    totals["utility"] = totals["reward"] - penalty * totals["total_pf"]
    return totals


def analyze(train, dev, penalty, ridge):
    if {r["group"] for r in train} & {r["group"] for r in dev}:
        raise ValueError("overlapping training and development groups")
    if not dev or not any(r["features"] is not None for r in dev):
        raise ValueError("no development opportunities reached")
    w = fit(train, penalty, ridge)
    def learned(x):
        return predict(w, x) > 0
    # Select pressure thresholds only on training data; include both constant policies.
    choices = sorted({r["features"][0] for r in train if r["features"] is not None})
    choices += [float("inf"), float("-inf")]
    thresholds = [(t, evaluate(train, lambda x: x[0] >= t, penalty)) for t in choices]
    best = max(thresholds, key=lambda pair: (pair[1]["utility"], -pair[1]["manager_pf"]))[0]
    spend = evaluate(train, learned, penalty)["manager_pf"]
    matched = min(thresholds, key=lambda pair: (
        abs(pair[1]["manager_pf"] - spend), -pair[1]["utility"]
    ))[0]
    routers = {
        "learned": learned, "always_ask": lambda x: True, "always_wait": lambda x: False,
        "train_best_fill": lambda x: x[0] >= best,
        "train_cost_matched_fill": lambda x: x[0] >= matched,
    }
    costs = {name: evaluate(dev, router, penalty) for name, router in routers.items()}
    report = {
        "estimator": "balanced-arm Horvitz-Thompson full-episode estimate",
        "development": costs,
        "train_best_fill_threshold": str(best),
        "train_cost_matched_fill_threshold": str(matched),
        "train_reached_by_arm": {a: sum(
            r["arm"] == a and r["features"] is not None for r in train
        ) for a in ("ASK", "WAIT")},
        "dev_reached_by_arm": {a: sum(
            r["arm"] == a and r["features"] is not None for r in dev
        ) for a in ("ASK", "WAIT")},
    }
    # Compare to pressure-only at the level of independent seed/question blocks.
    groups = sorted({r["group"] for r in dev})
    sums, ns = [], []
    for group in groups:
        rows = [r for r in dev if r["group"] == group]
        diff = (evaluate(rows, learned, penalty)["utility"]
                - evaluate(rows, routers["train_cost_matched_fill"], penalty)["utility"])
        sums.append(diff * len(rows))
        ns.append(len(rows))
    if len(groups) >= 2:
        rng = np.random.default_rng(18311)
        idx = rng.integers(0, len(groups), (2000, len(groups)))
        draws = np.asarray(sums)[idx].sum(1) / np.asarray(ns)[idx].sum(1)
        report["utility_difference_cluster_bootstrap_ci95"] = np.quantile(draws, [.025, .975]).tolist()
    return w, report


def compare_online(learned_root, fill_root):
    """Compare the two independently executed frozen policies on identical held-out units."""
    fields = ("benchmark", "actor", "manager", "budget", "penalty_per_pf", "train_groups",
              "dev_groups", "train_cost_matched_fill_threshold", "evidence_sha256", "opportunity_schedule")
    policies = [read(root / "policy.json") for root in (learned_root, fill_root)]
    if policies[1].get("policy_kind") != "train_cost_matched_fill" or (
        policies[0].get("policy_kind", "learned") != "learned"
    ):
        raise ValueError("expected learned and matched-fill policy runs in that order")
    if any(policies[0][key] != policies[1][key] for key in fields):
        raise ValueError("frozen policies do not have the same source experiment")
    policy = policies[0]
    used = set(policy["train_groups"]) | set(policy["dev_groups"])
    by_run = []
    family_by_unit = {}
    for root, applied_model in zip((learned_root, fill_root), policies):
        outcomes = {}
        for item in manifest(root):
            if item["condition"] != "mgr_learned":
                continue
            if any(item[key] != policy[key] for key in ("benchmark", "actor", "manager", "budget")):
                raise ValueError("online configuration differs from frozen training scope")
            unit = item["instance_id"]
            if family_by_unit.setdefault(unit, item["family"]) != item["family"]:
                raise ValueError("online unit has a different task family")
            group = (f"cb-seed:{item['seed']}" if item["benchmark"] == "cb" else f"bcp:{unit}")
            if group in used:
                raise ValueError("online split overlaps fitted/selection data")
            row = inspect_episode(root, item)
            if row["status"] != "scored" or row.get("total_nominal_pflops") is None:
                raise ValueError(f"require complete online score and cost for {unit}")
            verify_online_decision(root / item["output"], item, applied_model, row["manager_sessions"])
            outcomes[unit] = (group, [row["score"], row["total_nominal_pflops"],
                                      row["manager_nominal_pflops"], row["manager_sessions"],
                                      row["score"] - policy["penalty_per_pf"] * row["total_nominal_pflops"]])
        by_run.append(outcomes)
    learned, fill = by_run
    if not learned or learned.keys() != fill.keys():
        raise ValueError("online runs have different or empty instance sets")
    units = sorted(learned)
    if any(learned[u][0] != fill[u][0] for u in units):
        raise ValueError("online pair has different group IDs")
    names = ["reward", "total_pf", "manager_pf", "manager_sessions", "utility"]
    a, b = [np.array([r[u][1] for u in units]) for r in by_run]
    def means(v):
        return dict(zip(names, v.mean(axis=0).tolist()))
    report = {"n_pairs": len(units), "learned": means(a), "matched_fill": means(b),
              "learned_minus_matched_fill": means(a - b)}
    report["by_family"] = {}
    for family in sorted(set(family_by_unit.values())):
        mask = np.array([family_by_unit[u] == family for u in units])
        report["by_family"][family] = {
            "n_pairs": int(mask.sum()), "learned": means(a[mask]), "matched_fill": means(b[mask]),
            "learned_minus_matched_fill": means((a - b)[mask]),
        }
    groups = [learned[u][0] for u in units]
    unique = sorted(set(groups))
    report["n_groups"] = len(unique)
    if len(unique) >= 2:
        sums, ns = [], []
        for group in unique:
            mask = np.array([g == group for g in groups])
            sums.append((a - b)[mask].sum(axis=0))
            ns.append(int(mask.sum()))
        idx = np.random.default_rng(1447).integers(0, len(unique), (2000, len(unique)))
        draws = np.asarray(sums)[idx].sum(axis=1) / np.asarray(ns)[idx].sum(axis=1)[:, None]
        report["paired_group_bootstrap_ci95"] = dict(zip(
            names, np.quantile(draws, [.025, .975], axis=0).T.tolist()
        ))
    return report


def main(argv=None):
    argv = sys.argv[1:] if argv is None else argv
    if argv and argv[0] == "compare-online":
        cp = argparse.ArgumentParser(description=compare_online.__doc__)
        cp.add_argument("--learned", type=Path, required=True)
        cp.add_argument("--fill", type=Path, required=True)
        args = cp.parse_args(argv[1:])
        print(json.dumps(compare_online(args.learned, args.fill), indent=2, allow_nan=False))
        return
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--run", type=Path, required=True)
    ap.add_argument("--policy", type=Path, required=True)
    ap.add_argument("--fill-policy", type=Path,
                    help="also export the train-cost-matched fill comparator for online evaluation")
    ap.add_argument("--benchmark", choices=("cb", "bcp"), required=True)
    ap.add_argument("--actor", required=True)
    ap.add_argument("--manager", required=True)
    ap.add_argument("--budget", type=int, required=True)
    ap.add_argument("--penalty-per-pf", type=float, required=True, help="predeclare reward cost / PF")
    ap.add_argument("--ridge", type=float, default=1)
    ap.add_argument("--split-seed", type=int, default=7321)
    ap.add_argument("--dev-fraction", type=float, default=.3)
    args = ap.parse_args(argv)
    if not (0 < args.dev_fraction < 1 and math.isfinite(args.ridge) and args.ridge > 0
            and math.isfinite(args.penalty_per_pf) and args.penalty_per_pf >= 0):
        ap.error("invalid split fraction, ridge or cost penalty")
    rows = collect(args.run, args.benchmark, args.actor, args.manager, args.budget)
    groups = sorted({r["group"] for r in rows}, key=lambda g: hashlib.sha256(
        f"help-dev|{args.split_seed}|{g}".encode()).digest())
    if len(groups) < 3:
        ap.error("at least three independent seed/question groups are needed for a split")
    ndev = min(len(groups) - 1, max(1, round(len(groups) * args.dev_fraction)))
    devgroups = set(groups[:ndev])
    train = [r for r in rows if r["group"] not in devgroups]
    dev = [r for r in rows if r["group"] in devgroups]
    weights, report = analyze(train, dev, args.penalty_per_pf, args.ridge)
    by_unit = defaultdict(list)
    for row in rows:
        by_unit[row["unit"]].append(row["prefix"])
    both_reach = [v for v in by_unit.values() if all(v)]
    evidence = json.dumps(sorted(rows, key=lambda r: (r["unit"], r["arm"])),
                          sort_keys=True, separators=(",", ":"), allow_nan=False).encode()
    model = {
        "evidence_sha256": hashlib.sha256(evidence).hexdigest(),
        "opportunity_schedule": schedule_for(rows),
        "n_train_groups": len(groups) - ndev, "n_dev_groups": ndev,
        "version": VERSION, "features": list(FEATURES), "utility_difference_weights": weights,
        "benchmark": args.benchmark, "actor": args.actor, "manager": args.manager,
        "budget": args.budget, "penalty_per_pf": args.penalty_per_pf, "ridge": args.ridge,
        "split_seed": args.split_seed, "train_groups": sorted(set(groups) - devgroups),
        "dev_groups": sorted(devgroups), "n_pairs": len(by_unit), "both_reached": len(both_reach),
        "pairs_with_same_message_hash": sum(a == b for a,b in both_reach), **report,
    }
    outputs = {args.policy: model}
    if args.fill_policy:
        if args.fill_policy.resolve() == args.policy.resolve():
            ap.error("policy and fill-policy paths must differ")
        threshold = float(model["train_cost_matched_fill_threshold"])
        if math.isinf(threshold):
            # All real fill values are finite.
            fill_weights = [-math.copysign(1, threshold), 0, 0, 0, 0]
        else:
            # The model decision uses >0; the training threshold comparison used >=.
            fill_weights = [-math.nextafter(threshold, -math.inf), 1, 0, 0, 0]
        outputs[args.fill_policy] = {
            **model, "policy_kind": "train_cost_matched_fill",
            "utility_difference_weights": fill_weights,
        }
    if any(path.exists() for path in outputs):
        ap.error("use new paths to preserve frozen policy artifacts")
    for path, contents in outputs.items():
        path.parent.mkdir(parents=True, exist_ok=True)
        with path.open("x", encoding="utf-8") as f:
            json.dump(contents, f, indent=2, allow_nan=False)
            f.write("\n")
    print(json.dumps(model, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
