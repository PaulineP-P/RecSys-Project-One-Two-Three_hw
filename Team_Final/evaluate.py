"""Reproduce the two official evaluator outputs and the paired GSB comparison."""

import argparse
import csv
import hashlib
import json
import random
import statistics
import subprocess
import sys
from pathlib import Path

HERE = Path(__file__).resolve().parent


def save(path, value):
    with path.open("w", encoding="utf-8", newline="\n") as out:
        json.dump(value, out, indent=2, ensure_ascii=False)
        out.write("\n")


def run_evaluator(course, data, path, method=None):
    command = [sys.executable, str(course / "fkn_final_evaluate.py"), "--data-dir", str(data),
               "--predictions", str(path)]
    if method:
        command.extend(["--method", method])
    return json.loads(subprocess.run(command, check=True, capture_output=True, text=True).stdout)


def read_rankings(path):
    users = {}
    with path.open(encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            users.setdefault(row["user_id"], {})[int(row["rank"])] = row["ISIN"]
    return {u: [ranking[i] for i in range(1, 11)] for u, ranking in users.items()}


def paired(users, team, control):
    changes = [team[u] - control[u] for u in users]
    random_state = random.Random(42)
    samples = sorted(sum(random_state.choices(changes, k=len(users))) / len(users) for _ in range(10000))
    ci = statistics.quantiles(samples, n=40, method="inclusive")
    return {"users": len(users), "team": statistics.mean(team[u] for u in users),
            "control": statistics.mean(control[u] for u in users), "delta": statistics.mean(changes),
            "paired_bootstrap_95": [ci[0], ci[-1]], "higher": sum(x > 0 for x in changes),
            "lower": sum(x < 0 for x in changes), "equal": changes.count(0)}


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    for label in ("data-dir", "course-dir"):
        parser.add_argument("--" + label, type=Path, required=True)
    parser.add_argument("--predictions", type=Path, default=HERE / "predictions.csv")
    parser.add_argument("--control", type=Path, default=HERE / "results/matched_control.csv")
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    course = args.course_dir.resolve()
    protocol = json.loads((course / "protocol.json").read_text(encoding="utf-8"))
    expected = json.loads((course / "reference_metrics/result.json").read_text(encoding="utf-8"))
    ref_file = course / "reference_metrics/predictions.csv"
    if hashlib.sha256(ref_file.read_bytes()).hexdigest() != expected["prediction_sha256"]:
        raise ValueError("Reference CSV hash mismatch")
    args.out.mkdir(exist_ok=True, parents=True)
    reference = run_evaluator(course, args.data_dir, ref_file, "latest_buy")
    encoder = run_evaluator(course, args.data_dir, ref_file, "llmrec_encoder")
    for row in (reference, encoder):
        assert row["metrics"] == expected["metrics"][row["method"]]
    team = run_evaluator(course, args.data_dir, args.predictions)
    control = run_evaluator(course, args.data_dir, args.control)
    policy = json.loads((HERE / "method.json").read_text(encoding="utf-8"))
    assert team["method"] == policy["submission"] and control["method"] == policy["control"]
    assert all(row["protocol_sha256"] == expected["protocol_sha256"] for row in (team, control, reference, encoder))
    save(args.out / "evaluator_team.json", team)
    save(args.out / "evaluator_control.json", control)
    save(args.out / "course_references.json", expected)
    save(args.out / "reference_checks.json", {"latest_buy": reference, "llmrec_encoder": encoder})
    sys.path.insert(0, str(course / "far_trans_starter"))
    import starter
    _, _, history, truth, _, _ = starter.load_data(args.data_dir, protocol["cutoff"], protocol["horizon_days"])
    team_ranks = read_rankings(args.predictions)
    control_ranks = read_rankings(args.control)
    users = (course / "users.txt").read_text().splitlines()
    sparse = [u for u in users if 1 <= sum(history[u].values()) <= 3]
    long = [u for u in users if sum(history[u].values()) > 3]
    assert len(sparse) + len(long) == len(users) == 433
    assert all(team_ranks[u] == control_ranks[u] for u in long)
    ts = {u: starter.ndcg10(team_ranks[u], truth[u]) for u in users}
    cs = {u: starter.ndcg10(control_ranks[u], truth[u]) for u in users}
    checks = {name: paired(group, ts, cs) for name, group in
              (("all", users), ("one_to_three_prior_buys", sparse), ("more_than_three_prior_buys", long)) if group}
    assert abs(checks["all"]["team"] - team["metrics"]["ndcg_at_10"]) < 1e-12
    for group in (sparse, long):
        assert all(len(truth[u]) >= 3 for u in group)
    save(args.out / "paired_comparison.json", checks)
    print(json.dumps(checks, indent=2))


if __name__ == "__main__":
    main()
