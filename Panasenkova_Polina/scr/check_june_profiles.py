"""Reproduce June diagnostics from public FAR-Trans CSVs and optional saved Qwen rankings."""

import argparse
import csv
import json
import math
import zipfile
from collections import Counter, defaultdict
from functools import lru_cache
from pathlib import Path
from statistics import mean

import cohort
import template_tfidf as template
from course_starter import starter
from hw3_ablation.llm_tfidf_no_names import NO_NAME_FIELDS
from hw3_analysis.hw3_statistics import user_bootstrap


CUTOFF = "2021-06-01"
MAIN_RUN = "llm_sparse_full"
ABLATION_RUN = "hw3_ablation_no_names_full"
RESULTS = Path(__file__).resolve().parents[1] / "results"


def saved_rankings(run, methods, users, assets):
    with (run / "cohort_users.txt").open("r", encoding="utf-8-sig") as stream:
        cohort = [line.strip() for line in stream if line.strip()]
    if len(cohort) != len(users) or set(cohort) != users:
        raise ValueError(f"{run.name}: saved users and pre-cutoff cohort differ")

    tables = {method: defaultdict(dict) for method in methods}
    with (run / "predictions.csv").open("r", encoding="utf-8-sig", newline="") as stream:
        for row in csv.DictReader(stream):
            method = row["method"]
            if method in tables:
                ranks = tables[method][row["user_id"]]
                rank = int(row["rank"])
                if rank in ranks:
                    raise ValueError(f"{method}: duplicate rank in saved top ten")
                ranks[rank] = row["ISIN"]
    for method, table in tables.items():
        if set(table) != users:
            raise ValueError(f"{method}: prediction coverage differs from cohort")
        for uid, ranks in table.items():
            if ranks.keys() != set(range(1, 11)):
                raise ValueError(f"{method}: expected ranks 1 to 10")
            top = [ranks[i] for i in range(1, 11)]
            table[uid] = starter.validate_ranking(top, assets)
    return tables


def diagnose(data, outputs):
    assets, profiles, history, truth, end, _ = starter.load_data(data, CUTOFF, 30)
    warm = starter.select_users(profiles, history, "warm", 0, None)
    users = cohort.sparse_users(history, warm)
    nonempty = sum(bool(truth[u]) for u in users)
    if (len(users), len(assets), nonempty) != (5943, 767, 150):
        raise ValueError("June reference cohort requires 5943 users, 767 assets and 150 buyers")

    rankings = {}
    if outputs is not None:
        eligible = set(users)
        rankings = saved_rankings(outputs / MAIN_RUN, ["latest_buy", "template_tfidf", "llm_tfidf"],
                                  eligible, assets)
        rankings.update(saved_rankings(outputs / ABLATION_RUN, ["llm_tfidf_no_names"], eligible, assets))
    contexts = {u: {"eligible_asset_ids": assets.keys()} for u in users}
    recent = starter.recency_rankings(contexts, starter.popularity_scores(history, assets),
                                     starter.scan_recent_events(data, CUTOFF, assets))
    documents = {isin: template.asset_document(asset, CUTOFF) for isin, asset in assets.items()}
    vectorizer = template.TfidfVectorizer()
    vectors = vectorizer.fit_transform(documents)

    @lru_cache(maxsize=None)
    def rank(summary):
        scores = template.cosine_scores(vectorizer.transform(summary), vectors)
        return template.top_ten(scores, assets)

    totals = Counter()
    hits = defaultdict(Counter)
    scores = defaultdict(list)
    for uid in users:
        counts = history[uid]
        top = {"latest_buy": recent[uid]["latest_buy"],
               "template_tfidf": rank(template.user_summary(counts, assets, CUTOFF))}
        for method, rows in rankings.items():
            if method in top and top[method] != rows[uid]:
                raise ValueError(f"{method}: recomputed and saved top tens differ")
            top[method] = rows[uid]
        top["template_no_names"] = rank(template.user_summary(counts, assets, CUTOFF, NO_NAME_FIELDS))
        seen = set(counts)
        for kind, targets in (("repeat", truth[uid] & seen), ("new", truth[uid] - seen)):
            totals[kind] += len(targets)
            for method, ranking in top.items():
                hits[method][kind] += len(targets.intersection(ranking))
        for method, ranking in top.items():
            scores[method].append(starter.ndcg10(ranking, truth[uid]))

    methods = {
        method: {"hits_at_10": dict(hits[method]), "mean_ndcg_at_10": mean(values),
                 "mean_ndcg_at_10_nonempty": mean(v for u, v in zip(users, values) if truth[u])}
        for method, values in scores.items()
    }
    main_ref = json.loads((RESULTS / "dev_sparse_metrics.json").read_text(encoding="utf-8"))
    abl_ref = json.loads((RESULTS / "dev_ablation_comparison.json").read_text(encoding="utf-8"))
    for method in set(methods) - {"template_no_names"}:
        ref = main_ref.get(method) or abl_ref["metrics"][method]
        for metric in ("ndcg_at_10", "ndcg_at_10_nonempty"):
            if not math.isclose(methods[method]["mean_" + metric], ref[metric], rel_tol=0, abs_tol=1e-12):
                raise ValueError(f"{method}: {metric} differs from the historical reference")

    contrasts = {}
    for left, right in (("llm_tfidf", "template_tfidf"), ("llm_tfidf_no_names", "llm_tfidf"),
                        ("template_no_names", "template_tfidf"), ("llm_tfidf_no_names", "template_no_names"),
                        ("latest_buy", "llm_tfidf")):
        if left not in scores or right not in scores:
            continue
        diff = [a - b for a, b in zip(scores[left], scores[right])]
        stats = user_bootstrap(diff, resamples=10000, seed=42)
        contrasts[f"{left} minus {right}"] = {k: stats[k] for k in ("point_estimate", "ci95_low", "ci95_high")}
    return {
        "split": "June development", "cutoff_inclusive": CUTOFF, "end_exclusive": end,
        "cohort_users": len(users), "nonempty_truth_users": nonempty, "eligible_assets": len(assets),
        "target_user_asset_pairs": dict(totals), "methods": methods,
        "bootstrap": {"unit": "paired users, all cohort members", "seed": 42, "resamples": 10000,
                      "interval": "percentile 95%", "metric": "mean nDCG@10 difference"},
        "contrasts": contrasts,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True, help="FAR-Trans CSV directory")
    group = parser.add_mutually_exclusive_group()
    group.add_argument("--outputs-dir", type=Path, help="Parent of both saved run directories")
    group.add_argument("--archive", type=Path, help="ZIP containing both run directories under outputs/")
    parser.add_argument("--output", type=Path, help="Write aggregate JSON here (default: stdout)")
    args = parser.parse_args()
    if args.archive:
        with zipfile.ZipFile(args.archive) as archive:
            tail = f"outputs/{MAIN_RUN}/predictions.csv"
            matches = [p for p in archive.namelist() if p == tail or p.endswith("/" + tail)]
            if len(matches) != 1:
                parser.error(f"archive must contain one path ending in {tail}")
            outputs = zipfile.Path(archive, matches[0][:-len(f"{MAIN_RUN}/predictions.csv")])
            result = diagnose(args.data_dir, outputs)
    else:
        result = diagnose(args.data_dir, args.outputs_dir)
    rendered = json.dumps(result, indent=2, allow_nan=False)
    if args.output:
        args.output.write_text(rendered + "\n", encoding="utf-8")
    else:
        print(rendered)


if __name__ == "__main__":
    main()
