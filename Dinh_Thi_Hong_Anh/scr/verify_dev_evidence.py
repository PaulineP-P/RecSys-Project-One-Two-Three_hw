"""Verify the June case and, optionally, the aggregate scores from the saved rankings."""
import argparse
import hashlib
import json
from math import isclose, log2
from pathlib import Path

import pandas as pd

import far_trans_pilot_latest_only as latest
import far_trans_pilot_template_vs_llm as full

RESULTS = Path(__file__).resolve().parents[1] / "results"
SAVED_RANKINGS_SHA256 = "d42ac01ba2a25bfa76a35ad74550696a30e8ba2e2284096c1d63822cfb50c9d9"


def ndcg10(ranked, relevant):
    discounts = [1 / log2(rank + 1) for rank in range(1, 11)]
    dcg = sum(discount for asset, discount in zip(ranked, discounts) if asset in relevant)
    ideal = sum(discounts[:len(relevant)])
    return dcg / ideal if ideal else 0.0


class FixtureClient:
    def __init__(self, response):
        self.response = response

    def generate(self, prompt):
        return full.Generation(json.dumps(self.response))


def verify_case(case, history, truth, assets, space):
    user, = [u for u in history if u.startswith(case["user_prefix"])]
    rows = full._history_rows_for_prompt(history[user], assets)
    assert rows == case["reconstructed_prompt_rows"]
    assert sorted(truth[user]) == case["eligible_june_buys"]
    qwen = case["historical_qwen_top10"]
    assert len(set(qwen)) == len(qwen) == 10 and set(qwen) <= set(assets.index)
    methods = {
        "Full history": (full.run_template_baseline([user], history, assets, *space)[0][user], 3),
        "Latest only": (latest.run_template_baseline([user], history, assets, *space)[0][user], 1),
        "Saved Qwen ranking": (qwen, 4),
    }
    for method, (ranked, expected_rank) in methods.items():
        hits = [(rank, isin) for rank, isin in enumerate(ranked, 1) if isin in truth[user]]
        assert hits == [(expected_rank, "GRS014003032")]
        print(f"{method}: hit {hits[0][1]} at rank {expected_rank}, nDCG@10 {ndcg10(ranked, truth[user]):.6f}")
    response = case["constructed_test_response"]
    checked = full.build_llm_profile(history[user], assets, FixtureClient(response))
    for key, expected in case["expected_validator_output"].items():
        assert checked[key] == expected
    print(f"Constructed test: invalid_ids={checked['invalid_ids']}, parsed_ok={checked['parsed_ok']}, fallback={checked['fallback']}")
    return user


def verify_run(path, case_user, case, history, truth, assets, space):
    assert hashlib.sha256(path.read_bytes()).hexdigest() == SAVED_RANKINGS_SHA256, "Expected the original recommendations_llm.csv"
    saved = pd.read_csv(path, dtype={"customerID": str, "ISIN": str}).sort_values("rank")
    qwen = {}
    for user, group in saved.groupby("customerID", sort=False):
        assert group["rank"].tolist() == list(range(1, 11))
        ids = group["ISIN"].tolist()
        assert len(set(ids)) == 10 and set(ids) <= set(assets.index)
        qwen[user] = ids
    assert qwen[case_user] == case["historical_qwen_top10"]
    users = list(qwen)
    active = [u for u in users if truth.get(u)]
    assert (len(users), len(active)) == (100, 11)
    rankings = {
        "Template-full": full.run_template_baseline(users, history, assets, *space)[0],
        "Template-latest-only": latest.run_template_baseline(users, history, assets, *space)[0],
        "Qwen2.5-1.5B user profile": qwen,
    }
    expected = pd.read_csv(RESULTS / "dev_comparison.csv").set_index("method")
    for method, ranked in rankings.items():
        total = sum(ndcg10(ranked[u], truth.get(u, set())) for u in users)
        mean_all, mean_active = total / len(users), total / len(active)
        assert isclose(mean_all, expected.loc[method, "ndcg_at_10_all"], abs_tol=1e-12)
        assert isclose(mean_active, expected.loc[method, "ndcg_at_10_nonempty"], abs_tol=1e-12)
        print(f"{method}: all {mean_all:.8f}, with future buys {mean_active:.8f}")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--recommendations", type=Path, help="Original recommendations_llm.csv from the teaching run")
    args = parser.parse_args()
    case = json.loads((RESULTS / "dev_grounding_case.json").read_text(encoding="utf-8"))
    train, test, assets = full.load_data(args.data_dir, case["cutoff"], case["end_exclusive"], expected_excluded=38019)
    assert len(assets) == 767
    relevant_users = set(pd.read_csv(args.recommendations, usecols=["customerID"])["customerID"]) if args.recommendations else set()
    sample = train[train["customerID"].str.startswith(case["user_prefix"]) | train["customerID"].isin(relevant_users)]
    history = dict(tuple(sample.groupby("customerID")))
    truth = full.build_test_truth(test, assets.index)
    space = full.fit_asset_space(assets)
    user = verify_case(case, history, truth, assets, space)
    if args.recommendations:
        verify_run(args.recommendations, user, case, history, truth, assets, space)


if __name__ == "__main__":
    main()
