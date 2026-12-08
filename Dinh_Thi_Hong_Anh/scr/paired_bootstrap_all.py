import os, ast, numpy as np, pandas as pd
from far_trans_pilot_template_vs_llm import load_data

train, test, assets = load_data(os.path.expanduser('~/Downloads/FAR-Trans'), '2021-06-01', '2021-07-01')
eligible = set(assets.index)
users = [l.strip() for l in open('users.txt') if l.strip()]
hist = {u: set(g['ISIN']) for u, g in train.groupby('customerID')}
truth = {u: set(g['ISIN']) & eligible for u, g in test.groupby('customerID')}
eval_users = list(users)
print('evaluable users:', len(eval_users))

def load_recs(path):
    df = pd.read_csv(path, dtype=str)
    cols = {c.lower(): c for c in df.columns}
    ucol = next((cols[k] for k in ('customerid','user_id','user','customer_id') if k in cols), None)
    icol = next((cols[k] for k in ('isin','asset','asset_id','recommendations','top10','items') if k in cols), None)
    if ucol is None or icol is None:
        raise SystemExit(f'Не распознал колонки в {path}: {list(df.columns)}')
    out = {}
    if df.groupby(ucol).size().max() > 1:      # длинный формат
        if 'rank' in cols:
            df = df.assign(_r=df[cols['rank']].astype(float)).sort_values([ucol, '_r'])
        for u, g in df.groupby(ucol, sort=False):
            out[u] = list(g[icol])
    else:                                       # один ряд на пользователя
        for u, v in zip(df[ucol], df[icol]):
            v = str(v).strip()
            if v.startswith('['):
                out[u] = list(ast.literal_eval(v))
            else:
                out[u] = [x for x in v.replace('|', ',').replace(';', ',').replace(' ', ',').split(',') if x]
    return out

def ndcg10(rec, rel):
    dcg = sum(1/np.log2(i+2) for i, x in enumerate(rec[:10]) if x in rel)
    idcg = sum(1/np.log2(i+2) for i in range(min(len(rel), 10)))
    return dcg/idcg if idcg else 0.0

def scores(recs):
    return np.array([ndcg10(recs.get(u, []), truth.get(u, set())) for u in eval_users])

full_t = scores(load_recs('far_trans_out_full/recommendations_template.csv'))
last_t = scores(load_recs('far_trans_out_latest/recommendations_template.csv'))
llm    = scores(load_recs('far_trans_out_full/recommendations_llm.csv'))

for name, s, exp in [('full', full_t, 0.0296), ('latest-only', last_t, 0.0061), ('LLM', llm, 0.0110)]:
    print(f'{name}: mean={s.mean():.4f} (ожидалось {exp})')
    if abs(s.mean() - exp) > 5e-4:
        raise SystemExit('Среднее не совпало с отчётом, проверь формат рекомендаций/truth.')

rng = np.random.default_rng(0)
def boot(d, n=10000):
    m = [d[rng.integers(0, len(d), len(d))].mean() for _ in range(n)]
    return d.mean(), np.percentile(m, 2.5), np.percentile(m, 97.5)

for label, d in [('full - latest-only', full_t - last_t), ('LLM - full', llm - full_t), ('LLM - latest-only', llm - last_t)]:
    m, lo, hi = boot(d)
    print(f'{label}: {m:+.4f}  95% CI [{lo:+.4f}, {hi:+.4f}]  (n={len(d)})')

tab = pd.DataFrame({
    'user': [u[:8] for u in eval_users],
    'distinct_bought': [len(hist.get(u, ())) for u in eval_users],
    'truth_size': [len(truth.get(u, set())) for u in eval_users],
    'truth_already_bought': [len(truth.get(u, set()) & hist.get(u, set())) for u in eval_users],
    'full': full_t.round(3), 'latest_only': last_t.round(3), 'llm': llm.round(3),
})
tab['full_minus_latest'] = (tab.full - tab.latest_only).round(3)
tab = tab.reindex(tab.full_minus_latest.abs().sort_values(ascending=False).index)
print(tab.head(15).to_string(index=False))
tab.to_csv('per_user_ablation.csv', index=False)
