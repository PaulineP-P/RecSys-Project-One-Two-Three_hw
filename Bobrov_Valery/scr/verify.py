"""Independent raw-CSV and DCG checks on saved runs, without importing starter.py."""
import argparse
import csv
import hashlib
import json
import math
from collections import defaultdict
from pathlib import Path


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, required=True)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    out = args.output
    protocol = json.loads((out/"protocol.json").read_text())
    digest = protocol.pop("protocol_hash")
    assert hashlib.sha256(json.dumps(protocol,sort_keys=True).encode()).hexdigest() == digest
    for filename, expected in protocol["source_sha256"].items():
        with (args.data_dir/filename).open("rb") as stream:
            assert hashlib.file_digest(stream, "sha256").hexdigest() == expected
    eligible = set(protocol["eligible_assets"])
    users = set(protocol["users"])
    cutoff, end = protocol["cutoff"], protocol["end_exclusive"]
    targets, buys = defaultdict(set), defaultdict(list)
    checked = set()
    with (args.data_dir/"transactions.csv").open(newline="", encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            uid, isin, day = r["customerID"], r["ISIN"], r["timestamp"][:10]
            if uid not in users or isin not in eligible or r["transactionType"]!="Buy" or int(r["transactionID"]) < 0:
                continue
            key = tuple(r.values())
            if key in checked:
                continue
            checked.add(key)
            if day < cutoff:
                buys[uid].append((day, isin))
            elif day < end:
                targets[uid].add(isin)
    assets = {}
    with (args.data_dir/"asset_information.csv").open(newline="", encoding="utf-8-sig") as stream:
        for r in csv.DictReader(stream):
            i, t = r["ISIN"], r["timestamp"]
            if t[:10] < cutoff and (i not in assets or t > assets[i]["timestamp"]):
                assets[i] = r
    rows = [json.loads(x) for x in (out/"profiles.jsonl").read_text(encoding="utf-8").splitlines()]
    assert len(rows)==len({r["user_id"] for r in rows})
    assert {r["user_id"] for r in rows} == {u for u in users if 1<=len(buys[u])<=3}
    for r in rows:
        prompt = r["payload"]["messages"][0]["content"]
        inputs=json.loads(prompt.split("\n",1)[1])
        fields = ["assetCategory","assetSubCategory","marketID","sector","industry"]
        expected = []
        for day,i in sorted(buys[r["user_id"]]):
            values = {k: assets[i][k].strip() for k in fields}
            expected.append({"date":day,**{k:None if v in ("","nan","Not_Available") else v for k,v in values.items()}})
        assert inputs==expected
    predictions = defaultdict(list)
    with (out/"all_predictions.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            predictions[r["user_id"],r["method"]].append((int(r["rank"]),r["ISIN"]))
    scores = {}
    with (out/"all_per_user.csv").open(newline="") as stream:
        for r in csv.DictReader(stream):
            u,m = r["user_id"],r["method"]
            ranked = sorted(predictions[u,m])
            assert [k for k,_ in ranked] == list(range(1,11))
            assert len({i for _,i in ranked})==10 and all(i in eligible for _,i in ranked)
            truth=targets[u]
            dcg=sum(1/math.log2(k+1) for k,i in ranked if i in truth)
            ideal=sum(1/math.log2(k+1) for k in range(1,min(10,len(truth))+1))
            score=dcg/ideal if ideal else 0
            assert len(truth)==int(r["relevant_count"]) and math.isclose(score,float(r["ndcg_at_10"]),abs_tol=1e-14)
            scores[u,m]=score
    metrics=json.loads((out/"experiment.json").read_text())
    for name,group in metrics["groups"].items():
        members=users if name=="all" else set(metrics["sparse_users"])
        active=[u for u in members if targets[u]]
        for m,stat in group.items():
            assert stat["users"]==len(members) and stat["nonempty_truth_users"]==len(active)
            assert math.isclose(stat["ndcg_at_10"],sum(scores[u,m] for u in members)/len(members),abs_tol=1e-14)
            if active:
                assert math.isclose(stat["ndcg_at_10_nonempty"],sum(scores[u,m] for u in active)/len(active),abs_tol=1e-14)
    example=protocol["users"][30]
    audit=dict(users=len(users), method_user_scores=len(scores), checked_prompts=len(rows),
               cohort_position=31, example_truth=sorted(targets[example]),
               popularity_top10=sorted(predictions[example,"popularity"]), example_ndcg=scores[example,"popularity"])
    print(json.dumps(audit,indent=2))
    (out/"verification.json").write_text(json.dumps(audit,indent=2),encoding="utf-8")

if __name__=="__main__":
    main()
