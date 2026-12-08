"""Locate the future purchases in the full ranking and measure score ties."""
import argparse
import json
import re
from pathlib import Path
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
import starter
from run import values, read_json

p=argparse.ArgumentParser(description=__doc__)
p.add_argument("--data-dir", type=Path, required=True)
p.add_argument("--results", type=Path, default=Path("results"))
a=p.parse_args()
live=a.results/"live"
protocol=read_json(live/"protocol.json")
users, ids = protocol["users"], protocol["eligible_assets"]
assets=starter.latest_before(a.data_dir/"asset_information.csv","ISIN",protocol["cutoff"])
docs=[" ".join(v for v in values(assets[i]).values() if v) for i in ids]
vec=TfidfVectorizer(ngram_range=(1,2))
mat=vec.fit_transform(docs)
profiles={r["user_id"]:r for r in map(json.loads,(live/"profiles.jsonl").read_text(encoding="utf-8").splitlines())}
predictions={}
for r in starter.rows(live/"all_predictions.csv"):
    predictions.setdefault((r["user_id"],r["method"]),[]).append(r["ISIN"])
evidence=[]
for case in read_json(a.results/"days90"/"analysis.json")["cases"]:
    uid=users[case["user"]-1]
    q=profiles[uid]
    for method,profile in (("template",q["template"]),("qwen",q["generation"]["summary"])):
        if method=="qwen" and q["generation"]["fallback"]:
            profile=q["template"]
        vector=vec.transform([re.sub(r"\b\d{4}-\d{2}-\d{2}\b","",profile)])
        scores=(mat@vector.T).toarray().ravel()
        ordered=[ids[i] for i in np.argsort(-scores,kind="stable")]
        assert ordered[:10]==predictions[uid,method]
        for target in case["truth"]:
            score=scores[ids.index(target)]
            evidence.append(dict(user=case["user"],method=method,target=target,rank=ordered.index(target)+1,
                                 tied_scores=int(np.sum(scores==score)),higher_scores=int(np.sum(scores>score)),
                                 facts=values(assets[target]),template=q["template"],summary=q["generation"]["summary"]))
starter.json_file(a.results/"days90"/"full_ranks.json",evidence)
print([(r["user"],r["method"],r["rank"],r["higher_scores"],r["tied_scores"]) for r in evidence])
