#!/usr/bin/env python3
"""
Diagnostics for the pilot:
  Part A: why is the protocol window (1 Jun - 1 Jul 2021) empty (nDCG = nan)?
  Part B: why do Template and LLM both get 0.5000 in the open-ended window?

Run it in the same folder as far_trans_pilot_template_vs_llm.py, after the main
script has written its output folder:

    python diagnose_pilot.py --data-dir "$HOME/Downloads/FAR-Trans" --out-dir far_trans_out

It reuses load_data / get_pilot_users with the same defaults (seed 42, 'shortest',
100 users), so it inspects exactly the same pilot. The Top-10 lists do not depend on
the evaluation window, so the CSVs in --out-dir are valid for both windows
(as long as the main script was run WITHOUT --exclude-seen, as before).
"""
import argparse

import pandas as pd

from far_trans_pilot_template_vs_llm import (
    CUTOFF, build_test_truth, get_pilot_users, load_data, load_users_file, per_user_ndcg_at_10)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--data-dir", required=True)
    ap.add_argument("--out-dir", default="far_trans_out")
    ap.add_argument("--cutoff", default=CUTOFF)
    ap.add_argument("--window-end", default="2021-07-01")
    ap.add_argument("--pilot-size", type=int, default=100)
    ap.add_argument("--seed", type=int, default=42)
    ap.add_argument("--selection", default="shortest")
    ap.add_argument("--users-file", default=None, help="the course's 100 users (same file as for the main script)")
    ap.add_argument("--users-col", default=None)
    ap.add_argument("--part-b-window", choices=["protocol", "open"], default="protocol",
                    help="window for the truth used in Part B")
    a = ap.parse_args()

    # test = ALL Buy rows after the cutoff (no upper bound); we cut windows ourselves
    train, test, assets = load_data(a.data_dir, a.cutoff, eval_end=None)
    if a.users_file:
        pilot = load_users_file(a.users_file, train, a.users_col)
    else:
        pilot = get_pilot_users(train, a.pilot_size, a.seed, a.selection)
    ps = set(pilot)
    universe = set(assets.index)
    end = pd.Timestamp(a.window_end)

    print(f"\n=== Test data span: {test['timestamp'].min().date()} .. {test['timestamp'].max().date()} ===")

    # ---------------- Part A: why nan -------------------------------------
    print("\n=== PART A: do pilot users buy anything after the cutoff? ===")
    hist_len = train.groupby("customerID")["ISIN"].nunique()
    one_asset_users = set(hist_len[hist_len == 1].index)
    all_users = set(hist_len.index)
    windows = {f"protocol window ({a.cutoff} .. {a.window_end})": test[test["timestamp"] < end],
               "open window (all dates after cutoff)": test}
    for name, sub in windows.items():
        sp = sub[sub["customerID"].isin(ps)]
        elig = sp[sp["ISIN"].isin(universe)]
        print(f"\n[{name}]")
        print(f"  Buy rows in window (all users): {len(sub)}; "
              f"share with ISIN outside eligible universe: {(~sub['ISIN'].isin(universe)).mean():.1%}")
        print(f"  Pilot users with ANY buy:               {sp['customerID'].nunique()}/{len(ps)}")
        print(f"  Pilot users with an ELIGIBLE-asset buy: {elig['customerID'].nunique()}/{len(ps)}")
        for label, group in (("all train users", all_users), ("all one-asset users", one_asset_users)):
            share = sub[sub["customerID"].isin(group)]["customerID"].nunique() / len(group)
            print(f"  Base rate, {label}: {share:.2%} have a buy in this window")

    # ---------------- Part B: why 0.5000 ----------------------------------
    print(f"\n=== PART B: {a.part_b_window} window, users with truth ===")
    test_b = test[test["timestamp"] < end] if a.part_b_window == "protocol" else test
    truth_all = build_test_truth(test_b, assets.index)        # exclude_seen = False (as in the run)
    truth = {u: truth_all[u] for u in pilot if u in truth_all}
    tpl = pd.read_csv(f"{a.out_dir}/recommendations_template.csv", dtype={"customerID": str})
    llm = pd.read_csv(f"{a.out_dir}/recommendations_llm.csv", dtype={"customerID": str})
    recs_t = tpl.sort_values(["customerID", "rank"]).groupby("customerID")["ISIN"].apply(list).to_dict()
    recs_l = llm.sort_values(["customerID", "rank"]).groupby("customerID")["ISIN"].apply(list).to_dict()

    # (i) behaviour on ALL pilot users, independent of truth
    own = {u: set(train.loc[train["customerID"] == u, "ISIN"]) for u in pilot}
    top1_own_t = sum(recs_t[u][0] in own[u] for u in pilot)
    top1_own_l = sum(recs_l[u][0] in own[u] for u in pilot)
    print(f"Rank-1 is the user's own already-bought asset: Template {top1_own_t}/{len(pilot)}, "
          f"LLM {top1_own_l}/{len(pilot)}")

    # (ii) per-user table for users with truth
    nd_t, nd_l = per_user_ndcg_at_10(recs_t, truth), per_user_ndcg_at_10(recs_l, truth)
    rows = []
    for u, tr in truth.items():
        def hit_ranks(recs):
            return [i + 1 for i, x in enumerate(recs[u]) if x in tr]
        rows.append({
            "user": u,
            "n_truth": len(tr),
            "own_in_truth(repurchase)": bool(own[u] & tr),
            "truth_only_repurchase": tr <= own[u],
            "hit_ranks_template": hit_ranks(recs_t),
            "hit_ranks_llm": hit_ranks(recs_l),
            "ndcg_template": round(nd_t[u], 4),
            "ndcg_llm": round(nd_l[u], 4),
        })
    df = pd.DataFrame(rows)
    pd.set_option("display.width", 200, "display.max_columns", None)
    print(df.to_string(index=False))
    if len(df):
        print(f"\nUsers with truth: {len(df)}; with a repurchase of their own asset in truth: "
              f"{int(df['own_in_truth(repurchase)'].sum())}; "
              f"truth consists ONLY of repurchases: {int(df['truth_only_repurchase'].sum())}")
        print(f"Mean nDCG@10: Template {df['ndcg_template'].mean():.4f}, LLM {df['ndcg_llm'].mean():.4f}")
        print("Reading: if most 'hit_ranks' are [1] and 'own_in_truth' is True, 0.5000 mostly reflects "
              "repurchase of the already-bought asset, not a recommendation of a new one.\n"
              "Next: rerun the main script with --exclude-seen (open window) and compare.")


if __name__ == "__main__":
    main()
