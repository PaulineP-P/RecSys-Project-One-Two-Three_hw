#!/usr/bin/env python3
"""
Independent check of MY data handling and metric against the STARTER's numbers.

It rebuilds two trivial rules (only for this validation; they are NOT reported as the
provided baselines -- report the starter's own numbers):
  latest_buy : user's most recently bought distinct assets (repeat purchases allowed)
  popularity : assets bought by the most distinct historical users
and scores them with the same data loading, eligible universe, users file and nDCG@10
(binary gain, log2 discount, empty truth = 0 for the 'all users' average) as my pipeline.
If the numbers reproduce the starter's, my filtering, truth and metric agree with it.

    python validate_against_starter.py --data-dir "$HOME/Downloads/FAR-Trans" --users-file users.txt \
        --expected-excluded 38019 \
        --expect-latest 0.0277 0.2520 --expect-popularity 0.0286 0.2599
Tie-breaking / filling rules of the starter are unknown to me, so small gaps are possible;
the point is to find out whether the gap is zero, small, or large.
"""
import argparse

import numpy as np
import pandas as pd

from far_trans_pilot_template_vs_llm import CUTOFF, K, build_test_truth, load_data, load_users_file


def ndcg(recs, truth):
    dcg = sum(1.0 / np.log2(i + 2) for i, x in enumerate(recs[:K]) if x in truth)
    idcg = sum(1.0 / np.log2(i + 2) for i in range(min(len(truth), K)))
    return dcg / idcg if idcg > 0 else 0.0


def report(name, recs, users, truth, expect):
    sc = {u: ndcg(recs[u], truth[u]) for u in users if truth.get(u)}
    all_users = float(np.mean([sc.get(u, 0.0) for u in users]))
    nonempty = float(np.mean(list(sc.values()))) if sc else float("nan")
    print(f"{name:12s} mine: all={all_users:.4f} nonempty={nonempty:.4f} (n_nonempty={len(sc)})", end="")
    if expect:
        print(f" | starter: all={expect[0]:.4f} nonempty={expect[1]:.4f} "
              f"| diff: {all_users - expect[0]:+.4f} / {nonempty - expect[1]:+.4f}")
    else:
        print()


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--users-file", required=True)
    ap.add_argument("--cutoff", default=CUTOFF)
    ap.add_argument("--eval-end", default="2021-07-01")
    ap.add_argument("--expected-excluded", type=int, default=None)
    ap.add_argument("--keep-reconstructed", action="store_true")
    ap.add_argument("--expect-latest", type=float, nargs=2, default=None, metavar=("ALL", "NONEMPTY"))
    ap.add_argument("--expect-popularity", type=float, nargs=2, default=None, metavar=("ALL", "NONEMPTY"))
    a = ap.parse_args()

    train, test, assets = load_data(a.data_dir, a.cutoff, a.eval_end, not a.keep_reconstructed, a.expected_excluded)
    users = load_users_file(a.users_file, train)
    truth = build_test_truth(test, assets.index)

    # latest buy: most recent first; ties by transactionID (later first), then ISIN
    tr = train.sort_values(["timestamp", "transactionID"], ascending=[False, False])
    latest = {}
    for u in users:
        g = tr[tr["customerID"] == u]
        latest[u] = list(dict.fromkeys(g["ISIN"]))[:K]

    # popularity: number of distinct historical users per asset; ties by ISIN
    pop = train.groupby("ISIN")["customerID"].nunique().reset_index()
    pop = pop.sort_values(["customerID", "ISIN"], ascending=[False, True])
    top_pop = pop["ISIN"].tolist()[:K]
    popular = {u: top_pop for u in users}

    report("latest_buy", latest, users, truth, a.expect_latest)
    # hypothesis for a gap: the starter fills lists shorter than 10 with popular assets
    pop_order = pop["ISIN"].tolist()
    padded = {u: (latest[u] + [x for x in pop_order if x not in set(latest[u])])[:K] for u in users}
    report("latest+popfill", padded, users, truth, a.expect_latest)
    report("popularity", popular, users, truth, a.expect_popularity)
    print("Users with a recommendation list shorter than 10 (latest_buy):",
          sum(len(v) < K for v in latest.values()),
          "(the starter may fill these differently)")


if __name__ == "__main__":
    main()
