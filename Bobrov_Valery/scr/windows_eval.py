"""Evaluate the frozen HW3 recommendations under the predeclared 90-day window."""
import argparse
import csv
import json
from collections import defaultdict
from pathlib import Path
import starter


def read(path):
    return json.loads(path.read_text(encoding="utf-8"))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--results", type=Path, default=Path("results"))
    args = parser.parse_args()
    live = args.results / "live"
    extended = args.results / "days90"
    p30, p90 = [read(p / "protocol.json") for p in (live, extended)]
    assert {k for k in p30 if p30[k] != p90[k]} == {"protocol_hash", "end_exclusive"}
    assert (live / "predictions.csv").read_bytes() == (extended / "predictions.csv").read_bytes()
    users = p30["users"]
    catalog = set(p30["eligible_assets"])
    sparse = set(read(live / "experiment.json")["sparse_users"])
    preds = defaultdict(list)
    for r in starter.rows(live / "all_predictions.csv"):
        preds[r["user_id"], r["method"]].append(r["ISIN"])
    gold = defaultdict(set)
    for r in starter.rows(args.data_dir / "transactions.csv"):
        if (p90["cutoff"] <= r["timestamp"][:10] < p90["end_exclusive"]
                and r["transactionType"] == "Buy" and int(r["transactionID"]) >= 0
                and r["ISIN"] in catalog and r["customerID"] in users):
            gold[r["customerID"]].add(r["ISIN"])
    records = []
    for (u,m), ids in preds.items():
        records.append(dict(user_id=u, method=m, relevant_count=len(gold[u]),
                            ndcg_at_10=starter.ndcg10(ids, gold[u])))
    with (extended / "all_per_user.csv").open("w", newline="", encoding="utf-8") as f:
        writer=csv.DictWriter(f, fieldnames=records[0].keys())
        writer.writeheader()
        writer.writerows(records)
    methods=sorted({m for u,m in preds})
    summary={group:{m:starter.aggregate([r for r in records if r["method"]==m and r["user_id"] in selected])
                    for m in methods} for group,selected in (("all",users),("sparse",sparse))}
    baseline=read(extended/"metrics.json")
    for m,stats in baseline["methods"].items():
        assert stats==summary["all"][m]
    for u in users:
        assert set(read(live/"truth.json")[u]) <= gold[u]
    cases=[]
    for u in users:
        if u not in sparse or not gold[u]:
            continue
        def hits(m):
            return [(k,i) for k,i in enumerate(preds[u,m],1) if i in gold[u]]
        cases.append(dict(user=users.index(u)+1, truth=sorted(gold[u]), qwen=hits("qwen"),
                          template=hits("template"),popularity=hits("popularity"),
                          order_changed=preds[u,"template"]!=preds[u,"qwen"]))
    starter.json_file(extended/"analysis.json",dict(groups=summary,cases=cases,protocol_hash=p90["protocol_hash"]))
    print(json.dumps(dict(sparse=summary["sparse"],cases=cases),indent=2))

if __name__=="__main__":
    main()
